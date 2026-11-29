"""Pair feature selection and featurization of dataset pairs through the Rust featurizer."""

import logging

import numpy as np

from s2and import feature_port
from s2and.consts import LARGE_INTEGER
from s2and.data import ANDData, _resolve_signature_splits
from s2and.feature_schema import (
    DEFAULT_FEATURE_GROUPS as DEFAULT_FEATURE_GROUPS,
)
from s2and.feature_schema import (
    DEFAULT_NAMELESS_FEATURE_GROUPS as DEFAULT_NAMELESS_FEATURE_GROUPS,
)
from s2and.feature_schema import (
    FEATURE_SCHEMA,
)
from s2and.feature_schema import (
    NAME_DEPENDENT_FEATURE_GROUPS as NAME_DEPENDENT_FEATURE_GROUPS,
)
from s2and.runtime import require_arrow_backed_dataset

logger = logging.getLogger("s2and")

TupleOfArrays = tuple[np.ndarray, np.ndarray, np.ndarray | None]

# Coauthor similarity above this marks a label-0 training pair as suspicious.
_SUSPICIOUS_NEGATIVE_COAUTHOR_SIMILARITY = 0.95


class FeaturizationInfo:
    """
    Class to store information about how to generate features

    Inputs:
        features_to_use: List[str]
            list of feature types to use
    """

    legacy_paper_years = False

    def __init__(
        self,
        features_to_use: list[str] | None = None,
    ):
        if features_to_use is None:
            features_to_use = list(DEFAULT_FEATURE_GROUPS)
        self.features_to_use = list(features_to_use)

        self.feature_group_to_index: dict[str, list[int]] = {group: [] for group in DEFAULT_FEATURE_GROUPS}
        for index, feature in enumerate(FEATURE_SCHEMA):
            self.feature_group_to_index[feature.group].append(index)
        unknown_feature_groups = sorted(set(self.features_to_use) - set(self.feature_group_to_index))
        if unknown_feature_groups:
            known_feature_groups = ", ".join(sorted(self.feature_group_to_index))
            raise ValueError(
                f"Unknown feature group(s): {unknown_feature_groups}. Known feature groups: {known_feature_groups}"
            )

        self.number_of_features = len(FEATURE_SCHEMA)
        self.lightgbm_monotone_constraints = ",".join(
            str(feature.monotone_constraint) for feature in FEATURE_SCHEMA if feature.group in self.features_to_use
        )
        self.nameless_lightgbm_monotone_constraints = ",".join(
            str(feature.monotone_constraint)
            for feature in FEATURE_SCHEMA
            if feature.group in self.features_to_use and feature.group not in NAME_DEPENDENT_FEATURE_GROUPS
        )

    def selected_feature_indices(self) -> list[int]:
        """Return the canonical sorted feature columns selected by this configuration."""
        return sorted(
            {index for feature_group in self.features_to_use for index in self.feature_group_to_index[feature_group]}
        )

    def get_feature_names(self) -> list[str]:
        """Return selected feature names in canonical model column order."""
        return [feature.name for feature in FEATURE_SCHEMA if feature.group in self.features_to_use]


NUM_FEATURES = FeaturizationInfo().number_of_features


def _is_partial_supervision_label(label: int | float) -> bool:
    """Return whether a pair label encodes a partial-supervision constraint.

    Negative labels are constraints. ``NaN`` labels represent unlabeled
    inference pairs and therefore remain eligible for compute.

    Args:
        label: Pair label supplied to featurization.

    Returns:
        ``True`` only for negative labels.
    """

    return bool(label < 0)


def many_pairs_featurize(
    signature_pairs: list[tuple[str, str, int | float]],
    dataset: ANDData,
    featurizer_info: FeaturizationInfo,
    *,
    n_jobs: int,
    nameless_featurizer_info: FeaturizationInfo | None = None,
    nan_value: float = np.nan,
    delete_training_data: bool = False,
    total_ram_bytes: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Featurize many signature pairs of an Arrow-backed dataset with its Rust featurizer.

    Args:
        signature_pairs: The ``(signature_id_1, signature_id_2, label)`` pairs
            to featurize. Negative labels encode partial-supervision
            constraints; their rows are not computed and keep ``-LARGE_INTEGER``.
        dataset: An Arrow-backed dataset, such as one from ``build_training_anddata_from_arrow``.
        featurizer_info: Listing of feature groups to use. Its ``legacy_paper_years``
            selects the contract-1 paper-year rule.
        n_jobs: Native featurization threads.
        nameless_featurizer_info: FeaturizationInfo for the features that do
            not use any name features; those are not computed when ``None``.
        nan_value: The value to replace NaNs with in computed rows.
        delete_training_data: Whether to drop label-0 rows whose coauthor similarity
            exceeds 0.95.
        total_ram_bytes: Optional explicit RAM budget for native batch sizing.

    Returns:
        Tuple of (features, labels, nameless features or None).

    Raises:
        ValueError: If ``dataset`` is a JSON-built ``ANDData``.
    """
    require_arrow_backed_dataset(dataset, "many_pairs_featurize")
    signature_pairs = [(str(pair[0]), str(pair[1]), pair[2]) for pair in signature_pairs]
    labels = np.asarray([pair[2] for pair in signature_pairs], dtype=np.float64)
    computed_rows = [row for row, pair in enumerate(signature_pairs) if not _is_partial_supervision_label(pair[2])]
    main_indices = featurizer_info.selected_feature_indices()
    nameless_width = (
        None if nameless_featurizer_info is None else len(nameless_featurizer_info.selected_feature_indices())
    )
    if not computed_rows:
        logger.info("Pair featurization skipped compute: every pair is pre-labeled")
        features = np.full((len(signature_pairs), len(main_indices)), -float(LARGE_INTEGER))
        nameless_features = (
            None if nameless_width is None else np.full((len(signature_pairs), nameless_width), -float(LARGE_INTEGER))
        )
        return features, labels, nameless_features

    rust_featurizer = feature_port._get_rust_feature_data(dataset)
    all_computed = len(computed_rows) == len(signature_pairs)
    computed_pairs = signature_pairs if all_computed else [signature_pairs[row] for row in computed_rows]
    computed, _, computed_nameless = feature_port.featurize_pairs_with_rust(
        rust_featurizer,
        computed_pairs,
        featurizer_info,
        nameless_featurizer_info=nameless_featurizer_info,
        n_jobs=n_jobs,
        nan_value=nan_value,
        total_ram_bytes=total_ram_bytes,
    )
    if all_computed:
        # No partial-supervision rows: return the computed matrices without a second full copy.
        features, nameless_features = computed, computed_nameless
    else:
        # Skipped rows keep the sentinel; computed rows land in input order.
        features = np.full((len(signature_pairs), len(main_indices)), -float(LARGE_INTEGER))
        features[computed_rows] = computed
        nameless_features = None
        if nameless_width is not None and computed_nameless is not None:
            nameless_features = np.full((len(signature_pairs), nameless_width), -float(LARGE_INTEGER))
            nameless_features[computed_rows] = computed_nameless

    if delete_training_data:
        coauthor_index = featurizer_info.feature_group_to_index["coauthor_similarity"][1]
        coauthor_similarity = np.full(len(signature_pairs), -float(LARGE_INTEGER))
        if coauthor_index in main_indices and (
            np.isnan(nan_value) or nan_value <= _SUSPICIOUS_NEGATIVE_COAUTHOR_SIMILARITY
        ):
            # The main matrix already holds the column; a missing value fails the threshold either way.
            coauthor_similarity[computed_rows] = computed[:, main_indices.index(coauthor_index)]
        else:
            coauthor_info = FeaturizationInfo(features_to_use=["coauthor_similarity"])
            coauthor_values, _, _ = feature_port.featurize_pairs_with_rust(
                rust_featurizer,
                computed_pairs,
                coauthor_info,
                nameless_featurizer_info=None,
                n_jobs=n_jobs,
                nan_value=np.nan,
                total_ram_bytes=total_ram_bytes,
            )
            coauthor_similarity[computed_rows] = coauthor_values[
                :, coauthor_info.selected_feature_indices().index(coauthor_index)
            ]
        keep = ~((labels == 0) & (coauthor_similarity > _SUSPICIOUS_NEGATIVE_COAUTHOR_SIMILARITY))
        logger.info("Removed %d suspicious training rows", int((~keep).sum()))
        features = features[keep]
        labels = labels[keep]
        if nameless_features is not None:
            nameless_features = nameless_features[keep]
    return features, labels, nameless_features


def resolve_selection_pairs(
    dataset: ANDData,
) -> tuple[list[tuple[str, str, int | float]], list[tuple[str, str, int | float]]]:
    """Resolve train/validation pairs without accessing test-pair labels.

    Args:
        dataset: A ``mode='train'`` dataset.

    Returns:
        Tuple of (train_pairs, val_pairs).

    Raises:
        ValueError: If the dataset is not in training mode or the resolved
            splits contain the same unordered signature pair.
    """

    if dataset.mode != "train":
        raise ValueError(f"resolve_selection_pairs requires mode='train', got {dataset.mode!r}")
    if dataset.train_pairs is not None:
        train_pairs, val_pairs = dataset.fixed_train_val_pairs()
    else:
        train_signatures, val_signatures, _ = _resolve_signature_splits(dataset)
        train_pairs, val_pairs, _ = dataset.split_pairs(train_signatures, val_signatures, {})

    train_identities = {tuple(sorted((str(left), str(right)))) for left, right, _ in train_pairs}
    val_identities = {tuple(sorted((str(left), str(right)))) for left, right, _ in val_pairs}
    overlap = train_identities & val_identities
    if overlap:
        raise ValueError(
            "Pairwise train and validation splits overlap by unordered signature pair: "
            f"count={len(overlap)}, sample={sorted(overlap)[:5]}"
        )
    return train_pairs, val_pairs


def resolve_training_pairs(
    dataset: ANDData,
) -> tuple[
    list[tuple[str, str, int | float]],
    list[tuple[str, str, int | float]],
    list[tuple[str, str, int | float]],
]:
    """Resolve the train/val/test signature pairs for a training dataset.

    Args:
        dataset: A ``mode='train'`` dataset.

    Returns:
        Tuple of (train_pairs, val_pairs, test_pairs).

    Raises:
        ValueError: If the dataset is not in training mode.
    """
    if dataset.mode != "train":
        raise ValueError(f"resolve_training_pairs requires mode='train', got {dataset.mode!r}")
    if dataset.train_pairs is not None:
        return dataset.fixed_pairs()
    train_signatures, val_signatures, test_signatures = _resolve_signature_splits(dataset)
    return dataset.split_pairs(train_signatures, val_signatures, test_signatures)


def featurize(
    dataset: ANDData,
    featurizer_info: FeaturizationInfo,
    *,
    n_jobs: int = 1,
    nameless_featurizer_info: FeaturizationInfo | None = None,
    nan_value: float = np.nan,
    delete_training_data: bool = False,
    total_ram_bytes: int | None = None,
) -> tuple[TupleOfArrays, TupleOfArrays, TupleOfArrays] | TupleOfArrays:
    """Featurize the input dataset.

    Args:
        dataset: An Arrow-backed dataset, such as one from ``build_training_anddata_from_arrow``.
        featurizer_info: Listing of feature groups to use.
        n_jobs: Native featurization threads.
        nameless_featurizer_info: FeaturizationInfo for the features that do
            not use any name features; those are not computed when ``None``.
        nan_value: The value to replace NaNs with.
        delete_training_data: Whether to delete some suspicious training examples.
        total_ram_bytes: Optional explicit RAM input used for stage-wise memory budgeting.

    Returns:
        Train/val/test features and labels if mode is 'train'; features and
        labels for all pairs if mode is 'inference'.

    Raises:
        ValueError: If ``dataset`` is a JSON-built ``ANDData``.
    """
    require_arrow_backed_dataset(dataset, "featurize")
    if dataset.mode == "inference":
        logger.info("featurizing all pairs")
        all_pairs = dataset.all_pairs()
        all_features = many_pairs_featurize(
            all_pairs,
            dataset,
            featurizer_info,
            n_jobs=n_jobs,
            nameless_featurizer_info=nameless_featurizer_info,
            nan_value=nan_value,
            total_ram_bytes=total_ram_bytes,
        )
        logger.info("featurized all pairs")
        return all_features

    train_pairs, val_pairs, test_pairs = resolve_training_pairs(dataset)
    split_results = []
    for split_name, split_pairs, split_delete_training_data in (
        ("train", train_pairs, delete_training_data),
        ("val", val_pairs, False),
        ("test", test_pairs, False),
    ):
        logger.info("featurizing %s", split_name)
        split_results.append(
            many_pairs_featurize(
                split_pairs,
                dataset,
                featurizer_info,
                n_jobs=n_jobs,
                nameless_featurizer_info=nameless_featurizer_info,
                nan_value=nan_value,
                delete_training_data=split_delete_training_data,
                total_ram_bytes=total_ram_bytes,
            )
        )
        logger.info("featurized %s", split_name)
    train_features, val_features, test_features = split_results
    return train_features, val_features, test_features
