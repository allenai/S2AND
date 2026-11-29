"""Require the native block fill to equal featurizing, scoring and labeling each pair."""

from typing import Any

import numpy as np
import pytest
from sklearn.cluster import DBSCAN

from s2and.consts import LARGE_INTEGER
from s2and.feature_port import _get_rust_featurizer
from s2and.featurizer import FeaturizationInfo
from s2and.model import Clusterer, FastCluster, distances
from s2and.model.constraints import _orcid_name_waiver_setting
from s2and.production_model import NativeLightGBMBinaryClassifier
from s2and.rust_calls import _get_constraint_labels_block_upper_triangle_indexed_rust
from tests.helpers import build_arrow_training_dataset, build_dummy_dataset

BLOCK_SIZE = 7
FEATURES = ["year_diff", "name_similarity"]
# The nameless booster reads other columns, so a column mix-up changes its scores.
NAMELESS_FEATURES = ["year_diff", "affiliation_similarity", "coauthor_similarity"]


@pytest.fixture(scope="module")
def native_features(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Build a real Arrow featurizer with diverse paper and author metadata."""
    dataset = build_dummy_dataset("sparse_features", name_counts_index=True)
    arrow = build_arrow_training_dataset(dataset, tmp_path_factory.mktemp("sparse_features"))
    return _get_rust_featurizer(arrow)


def _block_pairs() -> list[tuple[int, int]]:
    return [(left, right) for left in range(BLOCK_SIZE) for right in range(left + 1, BLOCK_SIZE)]


@pytest.fixture(scope="module")
def native_block_scorers(native_features: Any, tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Any]:
    """A main and a nameless native LightGBM scorer trained on the test block's own feature rows.

    Splits then fall inside the real value ranges, so scores differ across pairs.
    """
    from lightgbm import LGBMClassifier

    rng = np.random.default_rng(11)
    directory = tmp_path_factory.mktemp("native_block_scorers")
    scorers = []
    for index, features in enumerate((FEATURES, NAMELESS_FEATURES)):
        info = FeaturizationInfo(features_to_use=features)
        rows = np.asarray(
            native_features.featurize_pairs_matrix_indexed(
                _block_pairs(), list(info.selected_feature_indices()), 1, np.nan
            )
        )
        labels = rng.integers(0, 2, size=len(rows))
        labels[0], labels[1] = 0, 1
        python_scorer = LGBMClassifier(
            n_estimators=8, num_leaves=4, min_child_samples=2, random_state=index, n_jobs=1, verbosity=-1
        ).fit(rows, labels)
        model_path = directory / f"model_{index}.txt"
        python_scorer.booster_.save_model(str(model_path))
        scorers.append(NativeLightGBMBinaryClassifier(model_path, n_jobs=1))
    return scorers[0], scorers[1]


def _featurize_then_score(
    clusterer: Clusterer,
    native_features: Any,
    supervision: dict[tuple[str, str], float],
) -> np.ndarray:
    """Return the block's condensed distances from the training featurizer and the classifiers.

    Each pair is featurized by `featurize_pairs_matrix_indexed`, scored by each
    classifier on its own columns, and overlaid with its constraint or supervision label.
    """
    pairs = _block_pairs()

    def model_distances(classifier: Any, info: FeaturizationInfo) -> np.ndarray:
        indices = list(info.selected_feature_indices())
        rows = np.asarray(native_features.featurize_pairs_matrix_indexed(pairs, indices, 1, np.nan))
        return 1.0 - classifier.predict_proba_positive(rows)

    scores = model_distances(clusterer.classifier, clusterer.featurizer_info)
    if clusterer.nameless_classifier is not None:
        assert clusterer.nameless_featurizer_info is not None
        nameless_scores = model_distances(clusterer.nameless_classifier, clusterer.nameless_featurizer_info)
        # Otherwise dropping the nameless booster would leave the distances unchanged.
        assert not np.array_equal(scores, nameless_scores)
        scores = (scores + nameless_scores) / 2
    labels = np.full(len(pairs), np.nan)
    if clusterer.use_default_constraints_as_supervision:
        labels = _get_constraint_labels_block_upper_triangle_indexed_rust(
            list(range(BLOCK_SIZE)),
            featurizer=native_features,
            large_integer=LARGE_INTEGER,
            dont_merge_cluster_seeds=clusterer.dont_merge_cluster_seeds,
            num_threads=1,
            orcid_name_waiver=_orcid_name_waiver_setting(clusterer),
        )
    offset_by_pair = {pair: offset for offset, pair in enumerate(pairs)}
    for (left, right), value in supervision.items():
        labels[offset_by_pair[(int(left), int(right))]] = float(value - LARGE_INTEGER)
    labeled = ~np.isnan(labels)
    scores[labeled] = labels[labeled] + LARGE_INTEGER
    return scores


@pytest.mark.parametrize(
    ("constraints", "overrides", "with_nameless"),
    [
        (True, True, True),
        (True, False, False),
        (False, True, False),
        # These leave pairs for the two boosters to score together.
        (False, True, True),
        (False, False, True),
    ],
)
def test_block_fill_matches_featurize_then_score(
    native_features: Any,
    native_block_scorers: tuple[Any, Any],
    monkeypatch: pytest.MonkeyPatch,
    constraints: bool,
    overrides: bool,
    with_nameless: bool,
) -> None:
    """The one-pass fill must give the per-pair reference's distance matrix, bit for bit."""
    ids = [str(index) for index in range(BLOCK_SIZE)]
    pairs = [(left, right) for index, left in enumerate(ids) for right in ids[index + 1 :]]
    supervision = (
        {pair: float(index % 2) for index, pair in enumerate(pairs) if index not in (2, 5, 13)} if overrides else {}
    )
    info = FeaturizationInfo(features_to_use=FEATURES)
    main, nameless = native_block_scorers
    kwargs = dict(
        signature_index_by_id={value: index for index, value in enumerate(ids)}, partial_supervision=supervision
    )

    clusterer = Clusterer(
        featurizer_info=info,
        classifier=main,
        nameless_featurizer_info=FeaturizationInfo(features_to_use=NAMELESS_FEATURES) if with_nameless else None,
        nameless_classifier=nameless if with_nameless else None,
        cluster_model=FastCluster(linkage="average"),
        n_jobs=2,
        use_default_constraints_as_supervision=constraints,
    )
    expected = _featurize_then_score(clusterer, native_features, supervision)
    # Small tiles cross tile edges inside the 7-signature block.
    for row_band, column_block in ((2, 3), (32, 64)):
        monkeypatch.setattr(distances, "_one_pass_tile_overrides", {"row_band": row_band, "column_block": column_block})
        filled = clusterer._make_distance_matrices_from_verified_rust_featurizer(
            {"block": ids}, native_features, **kwargs
        )["block"]
        assert filled.dtype == np.float64
        np.testing.assert_array_equal(filled.view(np.uint64), expected.view(np.uint64))
    # With constraints and overrides every pair is labeled; otherwise the scores
    # vary across pairs, so the comparison is not of constants.
    if not (constraints and overrides):
        assert len(np.unique(expected)) > 3


def test_other_cluster_models_are_rejected() -> None:
    """Only FastCluster reads the condensed distances that scoring builds."""
    with pytest.raises(TypeError, match="cluster_model must be a FastCluster, got DBSCAN"):
        Clusterer(
            featurizer_info=FeaturizationInfo(features_to_use=FEATURES),
            classifier=None,
            cluster_model=DBSCAN(metric="precomputed"),
        )


def test_python_classifiers_are_rejected(native_features: Any) -> None:
    """A classifier without a native booster cannot score pairs."""

    class PythonClassifier:
        def predict_proba(self, features: np.ndarray) -> np.ndarray:
            return np.tile([0.3, 0.7], (len(features), 1))

    ids = [str(index) for index in range(BLOCK_SIZE)]
    clusterer = Clusterer(
        featurizer_info=FeaturizationInfo(features_to_use=FEATURES),
        classifier=PythonClassifier(),
        cluster_model=FastCluster(linkage="average"),
        n_jobs=1,
    )
    with pytest.raises(TypeError, match="native LightGBM model"):
        clusterer._make_distance_matrices_from_verified_rust_featurizer(
            {"block": ids}, native_features, signature_index_by_id={value: index for index, value in enumerate(ids)}
        )
