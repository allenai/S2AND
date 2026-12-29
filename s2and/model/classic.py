"""Predict with classic ANDData inputs."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from s2and.corrections.block_corrections import average_linkage_cut, corrections_from_dataset
from s2and.corrections.profile_exclusions import (
    evict_profile_exclusion_violations,
    normalize_profile_exclusions,
    validate_profile_exclusions,
)
from s2and.corrections.seed_merging import seed_disallow_adjacency
from s2and.data import ANDData
from s2and.incremental_linking.policy import require_dataset_name_counts_binding_for_clusterer
from s2and.model_pairwise import clone_cluster_model, cut_linkage, validate_large_merge_params
from s2and.prediction_state import PredictionState
from s2and.runtime import RuntimeContext, build_runtime_context, require_arrow_backed_dataset
from s2and.supervision import normalize_partial_supervision, validate_seed_group_separations
from s2and.thread_config import resolve_n_jobs

from ._shared import _clusterer_with_prediction_params, _prediction_cluster_model_params, logger
from .bulk import (
    _cluster_model_params_for_block,
    _cluster_precomputed_blocks,
    _empty_first_signature_ids_from_featurizer,
)
from .constraints import _cluster_seeds_require_from_rust_featurizer, _RustFeaturizerPredictDataset
from .distances import _request_rust_featurizer
from .incremental import _dataset_altered_cluster_signatures

if TYPE_CHECKING:
    from .clusterer import Clusterer


def _validate_python_seed_separations(
    clusterer: Any,
    block_dict: Mapping[str, Sequence[str]],
    cluster_seeds_require: Mapping[str, int | str],
    partial_supervision: Mapping[tuple[str, str], int | float],
    incremental_dont_use_cluster_seeds: bool,
) -> None:
    """Reject caller distances that would join two seed groups the hard constraints keep apart.

    The constraints separate seed groups only with default constraints on.
    """
    if (
        partial_supervision
        and cluster_seeds_require
        and not incremental_dont_use_cluster_seeds
        and getattr(clusterer, "dont_merge_cluster_seeds", True)
        and getattr(clusterer, "use_default_constraints_as_supervision", True)
    ):
        validate_seed_group_separations(
            cluster_seeds_require,
            partial_supervision,
            {signature: key for key, signatures in block_dict.items() for signature in signatures},
        )


def _prediction_state_from_dataset(dataset: ANDData) -> PredictionState:
    """Snapshot prediction inputs without changing the dataset's collections."""
    return PredictionState(
        cluster_seeds_require=dict(dataset.cluster_seeds_require),
        cluster_seeds_disallow=set(dataset.cluster_seeds_disallow),
        altered_cluster_signatures=list(_dataset_altered_cluster_signatures(dataset)),
    )


def _normalize_required_seed_groups(cluster_seeds_require: Mapping[str, int | str]) -> dict[str, int | str]:
    """Normalize IDs before Rust reads them so linkage and seed restoration agree."""
    ids_by_string: dict[str, int | str] = {}
    normalized: dict[str, int | str] = {}
    for signature_id, group_id in cluster_seeds_require.items():
        if isinstance(group_id, int):
            group_key = str(int.__int__(group_id))
        elif isinstance(group_id, str):
            group_key = str.__str__(group_id)
        else:
            raise ValueError(f"Required seed group ID {group_id!r} must be an integer or string")
        try:
            group_key.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError(f"Required seed group ID {group_id!r} must be valid UTF-8") from exc
        previous = ids_by_string.setdefault(group_key, group_id)
        if previous != group_id:
            raise ValueError(f"Required seed group IDs {previous!r} and {group_id!r} have the same string form")
        normalized[signature_id] = group_key
    return normalized


def _predict_subblocked_multiple_letter_groups(
    self: Clusterer,
    block_dict_multiple_letter: dict[str, list[str]],
    *,
    alert_flag: bool,
    dataset: ANDData,
    cluster_model_params: dict[str, Any] | None,
    partial_supervision: dict[tuple[str, str], int | float],
    incremental_dont_use_cluster_seeds: bool,
    runtime_context: RuntimeContext,
    total_ram_bytes: int | None,
    rust_featurizer: object,
    cluster_seeds_disallow: set[tuple[str, str]] | None = None,
    explicit_cluster_seeds_require: dict[str, int | str] | None = None,
    prediction_state: PredictionState | None = None,
) -> dict[str, list[str]]:
    if len(block_dict_multiple_letter) == 0:
        return {}

    if alert_flag:
        logger.info("Note! There are no subblocks with multiple letter first names")
        logger.info("Running predict on subblocks with single letter first names")
    else:
        logger.info("Running predict on subblocks with multiple letter first names")

    # The Arrow bulk path is the only caller, and it always builds a Rust featurizer.
    ordered_blocks = {
        block_key: block_dict_multiple_letter[block_key] for block_key in sorted(block_dict_multiple_letter)
    }
    start = time.time()
    if not isinstance(dataset, _RustFeaturizerPredictDataset):
        raise TypeError("Rust subblock prediction requires prepared Rust featurizer metadata")
    pred_clusters, _ = self._predict_from_prepared_rust_featurizer(
        ordered_blocks,
        rust_featurizer,
        proxy_dataset=dataset,
        dists=None,
        cluster_model_params=cluster_model_params,
        partial_supervision=partial_supervision,
        incremental_dont_use_cluster_seeds=incremental_dont_use_cluster_seeds,
        runtime_context=runtime_context,
        total_ram_bytes=total_ram_bytes,
        explicit_cluster_seeds_require=explicit_cluster_seeds_require,
        resolved_cluster_seeds_disallow=set(cluster_seeds_disallow or ()),
        prediction_state=prediction_state,
    )
    logger.info("Finished Rust subblocks in %.3fs", time.time() - start)
    return pred_clusters


def predict(
    self: Clusterer,
    block_dict: dict[str, list[str]],
    dataset: ANDData,
    dists: dict[str, np.ndarray] | None = None,
    cluster_model_params: dict[str, Any] | None = None,
    partial_supervision: dict[tuple[str, str], int | float] | None = None,
    use_s2_clusters: bool = False,
    incremental_dont_use_cluster_seeds: bool = False,
    batching_threshold: int | None = None,
    runtime_context: RuntimeContext | None = None,
    total_ram_bytes: int | None = None,
    profile_exclusions: Iterable[tuple[Any, Any]] | None = None,
) -> tuple[dict[str, list[str]], dict[str, np.ndarray] | None]:
    """
    Predicts clusters

    Parameters
    ----------
    block_dict: Dict
        the block dict to predict clusters from
    dataset: ANDData
        the dataset
    dists: Dict
        (optional) precomputed distance matrices
    cluster_model_params: Dict
        Request-local clustering parameters, including incremental subblock phases.
    partial_supervision: Dict
        the dictionary of partial supervision provided with this dataset/these blocks
    use_s2_clusters: bool
        whether to "predict" using the clusters from Semantic Scholar's old system
    incremental_dont_use_cluster_seeds: bool
        whether to ignore dataset cluster seeds while resolving constraints in incremental flows
    batching_threshold: int | None
        Retired for ANDData. Use predict_from_arrow for subblocked prediction.
    total_ram_bytes: Optional[int]
        Optional explicit RAM budget for exact/non-incremental predict paths. When set, predict_helper
        uses it for pair-batch sizing and fails fast before allocating a block distance matrix that
        would exceed the usable budget.
    profile_exclusions: Iterable[tuple[Any, Any]] | None
        ``(anchor_signature_id, excluded_signature_id)`` pairs. The excluded mention never ends
        in the anchor's cluster; it is evicted from that cluster rather than vetoing its merges.

    Returns
    -------
    Dict: the predicted clusters
    Optional[Dict]: the predicted distance matrices. This is None when
    prediction builds and consumes the distances.

    Raises
    ------
    ValueError: A required seed group ID cannot be encoded as a string, or
        distinct IDs have the same string form when prediction builds distances.
    """

    if batching_threshold is not None:
        raise ValueError("Classic subblocked prediction is retired; use predict_from_arrow with batching_threshold")
    partial_supervision = normalize_partial_supervision(partial_supervision)
    if not use_s2_clusters and any(len(signatures) > 1 for signatures in block_dict.values()):
        self = _clusterer_with_prediction_params(self, cluster_model_params)
    if dists is None and not use_s2_clusters:
        require_arrow_backed_dataset(dataset, "Clusterer.predict without precomputed dists")
    if runtime_context is None:
        runtime_context = build_runtime_context("cluster_predict")

    prediction_state = _prediction_state_from_dataset(dataset)
    _validate_python_seed_separations(
        self,
        block_dict,
        prediction_state.cluster_seeds_require,
        partial_supervision,
        incremental_dont_use_cluster_seeds,
    )
    exclusions = normalize_profile_exclusions(profile_exclusions)
    if exclusions:
        if dists is not None or use_s2_clusters:
            raise ValueError("profile_exclusions cannot be used with precomputed dists or use_s2_clusters")
        validate_profile_exclusions(exclusions, prediction_state.cluster_seeds_require)
        prediction_state.profile_exclusions = exclusions

    # normal mode - everything goes through full block clustering
    logger.info("Running predict on full blocks - no subblocking")
    start = time.time()
    predict_helper = self.predict_helper
    if getattr(predict_helper, "__func__", None) is Clusterer._default_predict_helper:
        predict_helper = self._predict_with_normalized_supervision
    pred_clusters, dists = predict_helper(
        block_dict,
        dataset,
        dists=dists,
        cluster_model_params=cluster_model_params,
        partial_supervision=partial_supervision,
        use_s2_clusters=use_s2_clusters,
        incremental_dont_use_cluster_seeds=incremental_dont_use_cluster_seeds,
        runtime_context=runtime_context,
        total_ram_bytes=total_ram_bytes,
        prediction_state=prediction_state,
    )
    end = time.time()
    total_predict_time = end - start
    logger.info(f"Finished predict on full blocks. Time taken: {total_predict_time}")

    if exclusions:
        pred_clusters, _moved = evict_profile_exclusion_violations(
            pred_clusters, exclusions, prediction_state.cluster_seeds_require
        )
    return dict(pred_clusters), dists


def predict_eps_grid_from_rust_featurizer(
    self: Clusterer,
    block_dict: dict[str, list[str]],
    rust_featurizer: object,
    dists: Mapping[str, np.ndarray],
    eps_grid: Sequence[float],
    *,
    small_block_signatures: frozenset[str] | None = None,
) -> tuple[list[str], dict[float, np.ndarray]]:
    """Cluster every block at each EPS from precomputed distances and a Rust featurizer.

    The clusters at an EPS equal those of
    ``predict_from_rust_featurizer(block_dict, rust_featurizer)`` with
    ``cluster_model.eps`` set to it, when ``dists`` are the distances that call
    builds. See ``predict_eps_grid``.

    Args:
        block_dict: Blocks to cluster.
        rust_featurizer: Featurizer that holds every signature of the blocks. Name-conflict
            repair reads its first-name and ORCID facts.
        dists: Condensed distance matrix of every block with two or more signatures. A
            mapping may load each matrix on first access.
        eps_grid: EPS values to cut at.
        small_block_signatures: Signatures whose original surname block is small. Pass it
            when ``block_dict`` holds subblocks, which are smaller than their block;
            ``predict_from_arrow`` decides this before subblocking.

    Returns:
        The signatures in block order, and per EPS one cluster id per signature.

    Raises:
        ValueError: If the featurizer carries required cluster seeds. Precomputed
            distances do not hold them, as in ``predict_from_rust_featurizer``.
    """
    return self.predict_eps_grid(
        block_dict, _eps_grid_dataset(rust_featurizer), dists, eps_grid, small_block_signatures=small_block_signatures
    )


def _eps_grid_dataset(rust_featurizer: object) -> ANDData:
    """Build the seed-free proxy shared by public and release grid prediction."""
    if _cluster_seeds_require_from_rust_featurizer(rust_featurizer):
        raise ValueError(
            "cluster_seeds_require cannot be used with precomputed dists because require pairs "
            "would not be injected into the distance matrix"
        )
    proxy_dataset = _RustFeaturizerPredictDataset(
        cluster_seeds_require={},
        cluster_seeds_disallow=set(),
        signatures={},
        rust_featurizer=rust_featurizer,
    )
    return cast(ANDData, proxy_dataset)


def predict_eps_grid(
    self: Clusterer,
    block_dict: dict[str, list[str]],
    dataset: ANDData,
    dists: Mapping[str, np.ndarray],
    eps_grid: Sequence[float],
    *,
    small_block_signatures: frozenset[str] | None = None,
) -> tuple[list[str], dict[float, np.ndarray]]:
    """Cluster every block at each EPS from one linkage per block.

    Only the FastCluster cut depends on EPS, so each block is linked once and
    cut at every EPS. To compare with ``predict(block_dict, dataset)`` at the
    same EPS, use the distances and small-block scope of that request.

    Name-conflict repair runs here. Pass only matrices built from this dataset's
    rules and seeds. Corrections use the dataset's surname-block sizes by default.
    Pass the prediction request's small-block signatures to reproduce its year-gap
    bridges on a request that holds only part of a surname block.

    Args:
        block_dict: Blocks to cluster.
        dataset: Dataset whose cluster seeds constrain the clusters.
        dists: Condensed distance matrix of every block with two or more signatures.
            Each block's matrix is read once, so a mapping may load it on access.
        eps_grid: EPS values to cut at.
        small_block_signatures: Signatures whose original surname block is small, when
            ``block_dict`` holds subblocks; None lets the dataset or the blocks decide.

    Returns:
        The signatures in block order, and per EPS one cluster id per
        signature. Ids are unique across blocks.
    """
    signatures: list[str] = []
    ids_by_eps: dict[float, list[np.ndarray]] = {float(eps): [] for eps in eps_grid}
    for key in block_dict:
        if key not in dists:
            raise KeyError(f"Missing precomputed distance matrix for block '{key}'")
    for key, cuts in _block_labels_for_eps_grid(
        self, block_dict, dataset, dists.__getitem__, eps_grid, small_block_signatures=small_block_signatures
    ):
        offset = len(signatures)
        signatures.extend(block_dict[key])
        for eps, labels in cuts.items():
            _, block_ids = np.unique(labels, return_inverse=True)
            ids_by_eps[eps].append(offset + block_ids.astype(np.int64))
    return signatures, {
        eps: np.concatenate(ids) if ids else np.zeros(0, dtype=np.int64) for eps, ids in ids_by_eps.items()
    }


def _block_labels_for_eps_grid(
    self: Clusterer,
    block_dict: dict[str, list[str]],
    dataset: ANDData,
    load_distances: Callable[[str], np.ndarray],
    eps_grid: Sequence[float],
    *,
    small_block_signatures: frozenset[str] | None,
    preserve_input: bool = True,
) -> Iterator[tuple[str, dict[float, np.ndarray]]]:
    """Yield original production labels before the public grid makes IDs unique across blocks.

    Attachment ranks candidates by component key on ties. Renumbering even an
    identical bulk partition can therefore change the final assignment.
    Only loaders returning a fresh, disposable array may disable preserve_input.
    """
    if self.cluster_model.input_as_observation_matrix or _prediction_cluster_model_params(self, None) is not None:
        raise ValueError("predict_eps_grid needs a FastCluster over condensed distances and no prediction params")
    prediction_state = _prediction_state_from_dataset(dataset)
    disallow_adjacency = seed_disallow_adjacency(
        prediction_state.cluster_seeds_disallow, normalize_partial_supervision(None)
    )
    corrections = corrections_from_dataset(self, block_dict, dataset, small_block_signatures=small_block_signatures)
    seed_groups = self._repair_seed_groups(dataset, prediction_state)
    split_seed_groups = self._seeds_in_sight(dataset, prediction_state)
    large_merge = validate_large_merge_params(
        getattr(self.cluster_model, "large_merge_eps", None),
        getattr(self.cluster_model, "large_merge_min_size", None),
    )
    cuts = list(dict.fromkeys(map(float, eps_grid)))
    empty_first_ids = (
        _empty_first_signature_ids_from_featurizer(getattr(dataset, "rust_featurizer", None))
        if float(getattr(self.cluster_model, "close_pair_bonus", 0.0) or 0.0) > 0.0
        else None
    )
    for block_key, block_signatures in block_dict.items():
        if len(block_signatures) < 2:
            yield block_key, {eps: np.zeros(len(block_signatures), dtype=np.int64) for eps in cuts}
            continue
        cluster_model = clone_cluster_model(self.cluster_model)
        block_params = _cluster_model_params_for_block(
            self.cluster_model,
            {"preserve_input": preserve_input},
            block_signatures,
            dataset,
            empty_first_ids=empty_first_ids,
        )
        cluster_model.set_params(**block_params)
        block_distances = load_distances(block_key)
        # For caller-owned distances, free linkage's full-size scratch copy
        # before allocating pair codes. In-place linkage needs the codes first.
        tree = cluster_model.linkage_matrix(block_distances) if preserve_input else None
        block_codes = (
            None
            if corrections is None
            else corrections.codes_for(block_signatures, np.asarray(block_distances), resolve_n_jobs(self.n_jobs))
        )
        if tree is None:
            tree = cluster_model.linkage_matrix(block_distances)
        linkage_matrix = np.ascontiguousarray(tree, dtype=np.float64)
        del block_distances
        by_eps = {}
        for eps in cuts:
            cut = cut_linkage(
                linkage_matrix,
                eps,
                large_merge_eps=None if large_merge is None else large_merge[0],
                large_merge_min_size=None if large_merge is None else large_merge[1],
            )
            labels = self._finish_block_labels(
                block_signatures,
                cut,
                dataset,
                disallow_adjacency,
                prediction_state=prediction_state,
            )
            if corrections is not None:
                labels = corrections.apply(
                    block_signatures,
                    labels,
                    block_codes,
                    cut_height=average_linkage_cut(self.cluster_model, {"eps": float(eps)}),
                    forbidden=disallow_adjacency,
                    repair_seed_groups=seed_groups,
                    split_seed_groups=split_seed_groups,
                    block_key=block_key,
                )
            by_eps[eps] = np.asarray(labels)
        del block_codes
        yield block_key, by_eps


def predict_helper(
    self: Clusterer,
    block_dict: dict[str, list[str]],
    dataset: ANDData,
    dists: dict[str, np.ndarray] | None = None,
    cluster_model_params: dict[str, Any] | None = None,
    partial_supervision: dict[tuple[str, str], int | float] | None = None,
    use_s2_clusters: bool = False,
    incremental_dont_use_cluster_seeds: bool = False,
    runtime_context: RuntimeContext | None = None,
    total_ram_bytes: int | None = None,
    prediction_state: PredictionState | None = None,
) -> tuple[dict[str, list[str]], dict[str, np.ndarray] | None]:
    """
    Predicts clusters

    Parameters
    ----------
    block_dict: Dict
        the block dict to predict clusters from
    dataset: ANDData
        the dataset
    dists: Dict
        (optional) precomputed distance matrices
    cluster_model_params: Dict
        params to set on the cluster model
    partial_supervision: Dict
        the dictionary of partial supervision provided with this dataset/these blocks
    use_s2_clusters: bool
        whether to "predict" using the clusters from Semantic Scholar's old system
    incremental_dont_use_cluster_seeds: bool
        whether to ignore dataset cluster seeds while resolving constraints in incremental flows
    total_ram_bytes: Optional[int]
        Optional explicit RAM budget for pair-batch sizing and exact block-matrix allocation checks.

    Returns
    -------
    Dict: the predicted clusters
    Optional[Dict]: the predicted distance matrices. This is None when
    prediction builds and consumes the distances.
    """
    partial_supervision = normalize_partial_supervision(partial_supervision)
    _validate_python_seed_separations(
        self,
        block_dict,
        dataset.cluster_seeds_require if prediction_state is None else prediction_state.cluster_seeds_require,
        partial_supervision,
        incremental_dont_use_cluster_seeds,
    )
    return self._predict_with_normalized_supervision(
        block_dict,
        dataset,
        dists=dists,
        cluster_model_params=cluster_model_params,
        partial_supervision=partial_supervision,
        use_s2_clusters=use_s2_clusters,
        incremental_dont_use_cluster_seeds=incremental_dont_use_cluster_seeds,
        runtime_context=runtime_context,
        total_ram_bytes=total_ram_bytes,
        prediction_state=prediction_state,
    )


def _predict_with_normalized_supervision(
    self: Clusterer,
    block_dict: dict[str, list[str]],
    dataset: ANDData,
    *,
    partial_supervision: dict[tuple[str, str], int | float],
    dists: dict[str, np.ndarray] | None = None,
    cluster_model_params: dict[str, Any] | None = None,
    use_s2_clusters: bool = False,
    incremental_dont_use_cluster_seeds: bool = False,
    runtime_context: RuntimeContext | None = None,
    total_ram_bytes: int | None = None,
    prediction_state: PredictionState | None = None,
) -> tuple[dict[str, list[str]], dict[str, np.ndarray] | None]:
    """Predict after validating caller supervision at the entry point."""
    if not use_s2_clusters and any(len(signatures) > 1 for signatures in block_dict.values()):
        self = _clusterer_with_prediction_params(self, cluster_model_params)
    cluster_model_params = _prediction_cluster_model_params(self, cluster_model_params)
    if runtime_context is None:
        runtime_context = build_runtime_context("cluster_predict")

    if dists is not None and partial_supervision:
        raise ValueError(
            "partial_supervision cannot be used with precomputed dists because override pairs "
            "would not be injected into the distance matrix"
        )
    if use_s2_clusters:
        pred_clusters = defaultdict(list)
        for _, signature_list in block_dict.items():
            for _signature in signature_list:
                s2_cluster_key = dataset.signatures[_signature].author_id
                pred_clusters[s2_cluster_key].append(_signature)

        return dict(pred_clusters), dists

    if dists is not None:
        return _cluster_precomputed_blocks(
            self,
            block_dict,
            dataset,
            dists,
            cluster_model_params=cluster_model_params,
            incremental_dont_use_cluster_seeds=incremental_dont_use_cluster_seeds,
            prediction_state=prediction_state,
        )

    require_dataset_name_counts_binding_for_clusterer(self, dataset, context="Clusterer.predict_helper")
    if prediction_state is None:
        prediction_state = _prediction_state_from_dataset(dataset)
    native_state = replace(
        prediction_state,
        cluster_seeds_require=_normalize_required_seed_groups(prediction_state.cluster_seeds_require),
        # ANDData accepts self-disallows, which never affect a distinct signature pair.
        cluster_seeds_disallow={
            (left, right) for left, right in prediction_state.cluster_seeds_disallow if left != right
        },
    )
    rust_featurizer = _request_rust_featurizer(self, dataset, native_state)
    return self._predict_from_rust_featurizer(
        block_dict,
        rust_featurizer,
        cluster_model_params=cluster_model_params,
        partial_supervision=partial_supervision,
        incremental_dont_use_cluster_seeds=incremental_dont_use_cluster_seeds,
        runtime_context=runtime_context,
        total_ram_bytes=total_ram_bytes,
        cluster_seeds_disallow=(
            native_state.cluster_seeds_disallow if self.use_default_constraints_as_supervision else None
        ),
        prediction_state=prediction_state,
    )
