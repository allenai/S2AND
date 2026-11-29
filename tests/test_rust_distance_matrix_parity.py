from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from s2and import model_pairwise
from s2and.consts import HARD_LINKAGE_DISTANCE, LARGE_DISTANCE, LARGE_INTEGER
from s2and.data import ANDData
from s2and.feature_port import _get_rust_featurizer
from s2and.featurizer import FeaturizationInfo
from s2and.model import Clusterer, FastCluster
from s2and.prediction_state import PredictionState
from tests.helpers import build_arrow_training_dataset, build_dummy_dataset
from tests.model_helpers import constant_distance_classifier, native_classifier


@pytest.fixture(scope="module")
def parity_datasets(tmp_path_factory: pytest.TempPathFactory) -> tuple[ANDData, ANDData]:
    """Build the source dummy dataset and its Arrow-backed copy, both with request seeds."""

    source_dataset = build_dummy_dataset(
        "distance_matrix_source",
        name_counts_index=True,
    )
    rust_dataset = build_arrow_training_dataset(
        source_dataset,
        tmp_path_factory.mktemp("distance_matrix_rust_parity"),
    )
    cluster_seeds_require = {"3": "seed-a", "4": "seed-a", "5": "seed-b"}
    cluster_seeds_disallow = {("5", "6")}
    for dataset in (source_dataset, rust_dataset):
        dataset.cluster_seeds_require = dict(cluster_seeds_require)
        dataset.cluster_seeds_disallow = set(cluster_seeds_disallow)
    return source_dataset, rust_dataset


def _clusterer(
    *,
    batch_size: int,
    use_default_constraints_as_supervision: bool = False,
) -> Clusterer:
    info = FeaturizationInfo(features_to_use=["year_diff", "misc_features"])
    # Give each selected feature its own weight so dropping a column can change the score.
    trees = []
    for column, threshold in enumerate((2.0, 0.5, 1.5, 1.5, 0.5, 0.5)):
        weight = (column + 1) / 16
        trees.append(
            f"Tree={column}\nnum_leaves=2\nnum_cat=0\nsplit_feature={column}\nthreshold={threshold}\n"
            f"decision_type=10\nleft_child=-1\nright_child=-2\nleaf_value={-weight} {weight}\n"
        )
    return Clusterer(
        featurizer_info=info,
        classifier=native_classifier("".join(trees), info),
        cluster_model=FastCluster(linkage="average"),
        n_jobs=1,
        use_default_constraints_as_supervision=use_default_constraints_as_supervision,
        batch_size=batch_size,
    )


def test_anddata_and_direct_distance_matrices_and_constraints_match(
    parity_datasets: tuple[ANDData, ANDData],
) -> None:
    pair_chunk_size = 1
    _, rust_dataset = parity_datasets
    block = {"mixed": ["3", "4", "5", "6"]}

    rust_entry_matrix = _clusterer(
        batch_size=pair_chunk_size,
        use_default_constraints_as_supervision=True,
    ).make_distance_matrices(
        block,
        rust_dataset,
        disable_tqdm=True,
    )["mixed"]
    rust_direct_matrix = _clusterer(
        batch_size=pair_chunk_size,
        use_default_constraints_as_supervision=True,
    ).make_distance_matrices_from_rust_featurizer(
        block,
        _get_rust_featurizer(rust_dataset),
        pair_chunk_size=pair_chunk_size,
    )["mixed"]

    np.testing.assert_array_equal(rust_direct_matrix, rust_entry_matrix)
    assert rust_entry_matrix.dtype == np.float64
    # Condensed order: (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3).
    assert rust_entry_matrix.shape == (6,)
    assert rust_entry_matrix[0] == 0.0  # same required seed
    assert rust_entry_matrix[1] == LARGE_DISTANCE  # different required seeds
    assert rust_entry_matrix[5] == LARGE_DISTANCE  # explicit disallow
    assert 0.0 < rust_entry_matrix[2] < 1.0  # unconstrained classifier score


def test_rust_fastcluster_condensed_order_overrides_and_chunk_telemetry(
    parity_datasets: tuple[ANDData, ANDData],
) -> None:
    """Fail if an input column, pair order, or supervision override changes a distance."""
    prediction_state = PredictionState()
    _, rust_dataset = parity_datasets
    signatures = ["0", "1", "2", "3"]
    block = {"mixed": signatures}
    rust_featurizer: Any = _get_rust_featurizer(rust_dataset)

    unsupervised = _clusterer(
        batch_size=6,
    ).make_distance_matrices_from_rust_featurizer(
        block,
        rust_featurizer,
        pair_chunk_size=6,
    )["mixed"]
    clusterer = _clusterer(batch_size=6)
    by_id = {signature_id: index for index, signature_id in enumerate(rust_featurizer.signature_ids())}
    pairs = list(combinations((by_id[signature_id] for signature_id in signatures), 2))
    rows = rust_featurizer.featurize_pairs_matrix_indexed(
        pairs, list(clusterer.featurizer_info.selected_feature_indices()), 1, np.nan
    )
    expected = 1.0 - clusterer.classifier.predict_proba_positive(rows)
    np.testing.assert_array_equal(unsupervised.view(np.uint64), expected.view(np.uint64))
    expected[1] = 0.125  # (0, 2)
    expected[4] = 0.875  # (1, 3), supplied below in reverse order

    condensed = clusterer._make_distance_matrices_from_verified_rust_featurizer(
        block,
        rust_featurizer,
        partial_supervision={("0", "2"): 0.125, ("3", "1"): 0.875},
        pair_chunk_size=2,
        prediction_state=prediction_state,
    )["mixed"]

    np.testing.assert_array_equal(condensed.view(np.uint64), expected.view(np.uint64))
    telemetry = prediction_state.telemetry["rust_featurizer_make_dists"]
    assert telemetry["block_count"] == 1
    assert telemetry["pair_count"] == 6
    assert telemetry["chunk_count"] == 1
    assert telemetry["resolved_pair_chunk_size"] == 2
    assert telemetry["model_predict_seconds"] > 0.0


def test_predict_from_arrow_filters_real_rust_featurizer(
    parity_datasets: tuple[ANDData, ANDData],
) -> None:
    prediction_state = PredictionState()
    _, rust_dataset = parity_datasets
    signatures = ["0", "1", "2", "3"]
    block = {"mixed": signatures}
    assert not rust_dataset.arrow_dataset.has("specter")

    clusterer = _clusterer(batch_size=2)
    predicted_clusters, dists = clusterer._predict_from_arrow_request(
        block,
        rust_dataset.arrow_dataset,
        prediction_state=prediction_state,
    )

    predicted_ids = [signature_id for members in predicted_clusters.values() for signature_id in members]
    assert sorted(predicted_ids) == sorted(signatures)
    assert dists is None
    telemetry = prediction_state.telemetry["arrow_predict"]
    assert telemetry["signature_count"] == 4
    assert telemetry["featurizer_signature_count"] == 4
    assert telemetry["pair_count"] == 6


def test_every_path_gives_linkage_identical_hard_negatives(
    parity_datasets: tuple[ANDData, ANDData],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every matrix builder and clustering path gives linkage the same input."""
    _, rust_dataset = parity_datasets
    block = {"mixed": ["3", "4", "5", "6"]}
    partial_supervision = {("6", "3"): LARGE_DISTANCE}
    linkage_inputs: list[NDArray[np.float64]] = []
    real_linkage = model_pairwise._linkage_in_place

    def record_linkage(distances: NDArray[np.float64], method: str) -> Any:
        # The routine overwrites its input, so the record is a copy taken first.
        linkage_inputs.append(np.array(distances, copy=True))
        return real_linkage(distances, method)

    monkeypatch.setattr(model_pairwise, "_linkage_in_place", record_linkage)
    clusterer = _clusterer(batch_size=6, use_default_constraints_as_supervision=True)
    clusterer.classifier = constant_distance_classifier(0.2, features=clusterer.featurizer_info)
    rust_featurizer = _get_rust_featurizer(rust_dataset)
    stored = [
        clusterer.make_distance_matrices(
            block, rust_dataset, partial_supervision=partial_supervision, disable_tqdm=True
        )
    ]
    stored.append(
        clusterer.make_distance_matrices_from_rust_featurizer(
            block, rust_featurizer, partial_supervision=partial_supervision, pair_chunk_size=6
        )
    )
    for dists in stored:
        clusterer.predict(block, rust_dataset, dists=dists)
    clusterer.predict(block, rust_dataset, partial_supervision=partial_supervision)
    clusterer.predict_from_rust_featurizer(
        block,
        rust_featurizer,
        partial_supervision=partial_supervision,
        cluster_seeds_require=rust_dataset.cluster_seeds_require,
        cluster_seeds_disallow=rust_dataset.cluster_seeds_disallow,
    )

    # Pairs in condensed order: (3,4) (3,5) (3,6) (4,5) (4,6) (5,6).
    expected = np.where(stored[0]["mixed"] == LARGE_DISTANCE, HARD_LINKAGE_DISTANCE, stored[0]["mixed"])
    assert set(np.flatnonzero(expected == HARD_LINKAGE_DISTANCE)) >= {1, 2, 3, 5}
    assert len(linkage_inputs) == 4
    for linkage_input in linkage_inputs:
        np.testing.assert_array_equal(linkage_input, expected)


@pytest.mark.parametrize(("distance", "pair_chunk_size"), [(0.5, 1), (0.5001, 3)])
def test_fastcluster_stored_and_streaming_precision_at_threshold(
    parity_datasets: tuple[ANDData, ANDData],
    pair_chunk_size: int,
    distance: float,
) -> None:
    """Keep classifier distances and threshold decisions exact across backends."""
    _assert_fastcluster_precision_parity(
        parity_datasets,
        pair_chunk_size=pair_chunk_size,
        distance=distance,
        partial_supervision={},
        expected_clusters={frozenset({"0", "1", "2"})}
        if distance <= 0.5
        else {frozenset({"0"}), frozenset({"1"}), frozenset({"2"})},
    )


def test_fastcluster_precision_preserves_merge_order(
    parity_datasets: tuple[ANDData, ANDData],
) -> None:
    """Avoid a float16 tie that merges the wrong first pair at the threshold."""
    _assert_fastcluster_precision_parity(
        parity_datasets,
        pair_chunk_size=1,
        distance=0.9,
        partial_supervision={("0", "1"): 0.5001, ("0", "2"): 0.4999},
        expected_clusters={frozenset({"0", "2"}), frozenset({"1"})},
    )


def _assert_fastcluster_precision_parity(
    parity_datasets: tuple[ANDData, ANDData],
    *,
    pair_chunk_size: int,
    distance: float,
    partial_supervision: dict[tuple[str, str], float],
    expected_clusters: set[frozenset[str]],
) -> None:
    """Exercise stored matrices and streaming prediction with real featurizers."""
    _, rust_dataset = parity_datasets
    block = {"threshold": ["0", "1", "2"]}
    clusterer = _clusterer(batch_size=pair_chunk_size)
    width = len(clusterer.featurizer_info.selected_feature_indices())
    classifier = constant_distance_classifier(distance, features=width)
    clusterer.classifier = classifier
    scored_distance = 1.0 - classifier.predict_proba_positive(np.zeros((1, width)))[0]
    pairs = [("0", "1"), ("0", "2"), ("1", "2")]
    # Supervised values pass through the existing negative-label encoding.
    expected_distances = [
        partial_supervision[pair] - LARGE_INTEGER + LARGE_INTEGER if pair in partial_supervision else scored_distance
        for pair in pairs
    ]
    rust_featurizer = _get_rust_featurizer(rust_dataset)
    matrices = [
        clusterer.make_distance_matrices(
            block, rust_dataset, partial_supervision=partial_supervision, disable_tqdm=True
        )
    ]
    matrices.append(
        clusterer.make_distance_matrices_from_rust_featurizer(
            block,
            rust_featurizer,
            partial_supervision=partial_supervision,
            pair_chunk_size=pair_chunk_size,
        )
    )
    for stored in matrices:
        assert stored["threshold"].dtype == np.float64
        np.testing.assert_array_equal(stored["threshold"], expected_distances)

    params = {"eps": 0.5}
    for stored in matrices:
        for clusters, _ in (
            clusterer.predict(block, rust_dataset, dists=stored, cluster_model_params=params),
            clusterer.predict_from_rust_featurizer(
                block, rust_featurizer, dists=stored, cluster_model_params=params, cluster_seeds_require={}
            ),
        ):
            assert {frozenset(members) for members in clusters.values()} == expected_clusters
    for clusters, returned_distances in (
        clusterer.predict(block, rust_dataset, cluster_model_params=params, partial_supervision=partial_supervision),
        clusterer.predict_from_rust_featurizer(
            block,
            rust_featurizer,
            cluster_model_params=params,
            partial_supervision=partial_supervision,
            cluster_seeds_require={},
        ),
    ):
        assert {frozenset(members) for members in clusters.values()} == expected_clusters
        assert returned_distances is None
