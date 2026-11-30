from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import s2and.model as model_module
from s2and.consts import LARGE_DISTANCE
from s2and.corrections.profile_exclusions import _set_condensed_pairs
from s2and.data import _upper_triangle_pair_indices
from s2and.featurizer import FeaturizationInfo
from s2and.model import Clusterer, bulk, distances
from s2and.pair_codes import condensed_index, condensed_row_start
from s2and.prediction_state import PredictionState
from tests.helpers import build_arrow_training_dataset, build_dummy_dataset
from tests.model_helpers import constant_distance_classifier


@pytest.mark.parametrize("width", [2, 5, 65_536, 65_537, 3_000_017])
def test_condensed_index_round_trips_at_large_row_boundaries(width: int) -> None:
    total = width * (width - 1) // 2
    pairs: list[tuple[int, int]] = []
    offsets: list[int] = []
    for row in sorted({0, width // 2, width - 2} - {width - 1}):
        remaining = width - row
        start = total - remaining * (remaining - 1) // 2
        assert condensed_row_start(width, row) == start
        for col, offset in ((row + 1, start), (width - 1, start + remaining - 2)):
            assert _upper_triangle_pair_indices(width, offset) == (row, col)
            assert distances._condensed_pair_index(width, row, col) == offset
            pairs.append((row, col))
            offsets.append(offset)
    left, right = np.asarray(pairs, dtype=np.int64).T
    np.testing.assert_array_equal(condensed_index(width, left, right), offsets)
    np.testing.assert_array_equal(condensed_index(width, right, left), offsets)


@pytest.mark.parametrize("dtype", [np.int8, np.int32, np.int64, np.uint8, np.uint32, np.uint64])
@pytest.mark.parametrize("width", [3, 4_000_000_000])
def test_condensed_offsets_match_python_integers(dtype: type[np.integer], width: int) -> None:
    last = min(width - 1, int(np.iinfo(dtype).max))
    pairs = [(0, 1), (last // 2, last), (last - 1, last)]
    left, right = np.array(pairs, dtype=dtype).T
    expected = [width * row - row * (row + 1) // 2 for row, _ in pairs]

    starts = condensed_row_start(width, left)
    assert starts.dtype == (np.uint64 if dtype == np.uint64 else np.int64)
    assert starts.tolist() == expected
    offsets = condensed_index(width, right, left)
    assert np.issubdtype(offsets.dtype, np.integer)
    assert offsets.tolist() == [start + col - row - 1 for start, (row, col) in zip(expected, pairs, strict=True)]
    if width == 3:
        assert np.arange(3)[offsets].tolist() == offsets.tolist()


def test_condensed_offsets_accept_mixed_integer_endpoints() -> None:
    width = 4_000_000_000
    left = np.array([width - 2], dtype=np.uint64)
    right = np.array([width - 1], dtype=np.int64)
    last_pair = width * (width - 1) // 2 - 1
    assert condensed_index(width, left, right).tolist() == [last_pair]
    assert condensed_index(width, int(left[0]), int(right[0])) == last_pair
    assert condensed_row_start(width, int(left[0])) == last_pair
    assert condensed_index(width, np.array([0], dtype=np.uint8), width - 1).tolist() == [width - 2]


def test_condensed_override_order_and_exclusion_diagonal() -> None:
    for left, right in ((1, 0), (1, 1)):
        with pytest.raises(ValueError, match="Expected left < right"):
            distances._condensed_pair_index(3, left, right)
    distances_out = np.zeros(3)
    _set_condensed_pairs(distances_out, 3, np.array([2, 0, 1]), np.array([0, 0, 1]), 1.0)
    np.testing.assert_array_equal(distances_out, [0.0, 1.0, 0.0])


def _clusterer(
    *,
    cluster_model: model_module.FastCluster | None,
    use_default_constraints_as_supervision: bool = False,
) -> Clusterer:
    return Clusterer(
        featurizer_info=FeaturizationInfo(features_to_use=["year_diff", "misc_features"]),
        classifier=None,
        cluster_model=cluster_model,
        n_jobs=1,
        use_default_constraints_as_supervision=use_default_constraints_as_supervision,
        batch_size=2,
    )


def test_rust_distance_matrix_propagates_ram_bounded_chunk_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail if the plan or matrix guard loses the RAM limit before the native fill."""
    captured: dict[str, Any] = {}

    def chunk_plan(_num_features: int, **kwargs: Any) -> SimpleNamespace:
        captured["plan_total_pairs"] = kwargs["total_pairs"]
        captured["plan_total_ram_bytes"] = kwargs["total_ram_bytes"]
        return SimpleNamespace(chunk_pairs=1)

    def allocation_guard(**kwargs: Any) -> None:
        captured["guard_total_ram_bytes"] = kwargs["total_ram_bytes"]
        # The guard reads resident memory, which must already hold the booster.
        captured["guard_saw_loaded_booster"] = clusterer.classifier._scorer is not None

    def fill_distances(indices: list[int], output: np.ndarray, *_args: Any, **_kwargs: Any) -> None:
        captured["filled_indices"] = indices
        captured["filled_dtype"] = output.dtype
        output[:] = 0.25

    monkeypatch.setattr(distances, "_compute_predict_batch_chunk_plan", chunk_plan)
    monkeypatch.setattr(distances, "_guard_predict_block_matrix_allocation", allocation_guard)
    featurizer = SimpleNamespace(signature_ids=lambda: ["0", "1"], fill_block_distances_indexed=fill_distances)
    clusterer = _clusterer(cluster_model=None)
    clusterer.classifier = constant_distance_classifier(0.25, features=clusterer.featurizer_info)
    state = PredictionState()
    output = clusterer._make_distance_matrices_from_verified_rust_featurizer(
        {"block": ["0", "1"]},
        featurizer,
        total_ram_bytes=123,
        prediction_state=state,
    )

    assert captured == {
        "guard_total_ram_bytes": 123,
        "guard_saw_loaded_booster": True,
        "plan_total_pairs": 1,
        "plan_total_ram_bytes": 123,
        "filled_indices": [0, 1],
        "filled_dtype": np.float64,
    }
    assert state.telemetry["rust_featurizer_make_dists"]["resolved_pair_chunk_size"] == 1
    assert output["block"].dtype == np.float64
    np.testing.assert_array_equal(output["block"], [0.25])


def test_predict_from_rust_featurizer_streams_only_nontrivial_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prediction_state = PredictionState()
    make_calls: list[tuple[str, ...]] = []
    cluster_calls: list[tuple[str, tuple[str, ...]]] = []
    shared_index = {str(index): index for index in range(5)}
    index_calls = 0

    def build_index(_featurizer: object) -> dict[str, int]:
        nonlocal index_calls
        index_calls += 1
        return shared_index

    def make_dists(
        self: Clusterer,
        block_dict: dict[str, list[str]],
        _featurizer: object,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:
        make_calls.append(tuple(block_dict))
        assert kwargs["signature_index_by_id"] is shared_index
        block_key, signatures = next(iter(block_dict.items()))
        kwargs["prediction_state"].telemetry["rust_featurizer_make_dists"] = {
            "block_count": 1,
            "pair_count": len(signatures) * (len(signatures) - 1) // 2,
        }
        return {block_key: np.zeros(len(signatures) * (len(signatures) - 1) // 2)}

    def cluster_block(
        _self: Clusterer,
        signatures: list[str],
        _pairwise_proba: np.ndarray,
        _cluster_model_params: dict[str, Any],
        _dataset: object,
        _disallowed_ids: set[str],
        *,
        block_key: str,
        incremental_dont_use_cluster_seeds: bool,
        corrections: object = None,
    ) -> list[int]:
        cluster_calls.append((block_key, tuple(signatures)))
        return [0] * len(signatures)

    monkeypatch.setattr(bulk, "_build_signature_index_by_id", build_index)
    monkeypatch.setattr(Clusterer, "_make_distance_matrices_from_verified_rust_featurizer", make_dists)
    monkeypatch.setattr(Clusterer, "_cluster_one_block_with_logging", cluster_block)

    clusterer = _clusterer(cluster_model=None)
    result, dists = clusterer._predict_from_rust_featurizer(
        {
            "empty": [],
            "singleton": ["4"],
            "a": ["0", "1"],
            "b": ["2", "3"],
        },
        SimpleNamespace(name_conflict_facts=lambda: ([], [])),
        cluster_seeds_require={},
        prediction_state=prediction_state,
    )

    assert dists is None
    assert index_calls == 1
    assert make_calls == [("a",), ("b",)]
    assert cluster_calls == [("a", ("0", "1")), ("b", ("2", "3"))]
    assert result == {
        "singleton_0": ["4"],
        "a_0": ["0", "1"],
        "b_0": ["2", "3"],
    }
    telemetry = prediction_state.telemetry["rust_featurizer_predict"]
    assert telemetry["make_dists_block_count"] == 4
    assert telemetry["make_dists_pair_count"] == 2


def test_predict_from_rust_featurizer_skips_setup_for_only_trivial_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prediction_state = PredictionState()

    def unexpected(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("trivial blocks must not run pairwise prediction setup")

    monkeypatch.setattr(bulk, "_build_signature_index_by_id", unexpected)
    monkeypatch.setattr(Clusterer, "_make_distance_matrices_from_verified_rust_featurizer", unexpected)
    monkeypatch.setattr(Clusterer, "_cluster_one_block_with_logging", unexpected)

    clusterer = _clusterer(cluster_model=None)
    result, dists = clusterer._predict_from_rust_featurizer(
        {"empty": [], "first": ["0"], "second": ["1"]},
        object(),
        cluster_seeds_require={},
        prediction_state=prediction_state,
    )

    assert dists is None
    assert result == {"first_0": ["0"], "second_0": ["1"]}
    telemetry = prediction_state.telemetry["rust_featurizer_predict"]
    assert telemetry["make_dists_block_count"] == 3
    assert telemetry["make_dists_pair_count"] == 0


def test_predict_from_rust_featurizer_rejects_seeds_with_precomputed_dists() -> None:
    for seed_mode in ("explicit_disallow", "explicit_require", "native_require"):
        native_seeds = [("0", "c0"), ("1", "c1")] if seed_mode == "native_require" else []
        featurizer = SimpleNamespace(cluster_seeds_require=lambda _seeds=native_seeds: _seeds)
        kwargs: dict[str, Any] = {}
        if seed_mode == "explicit_disallow":
            kwargs = {"cluster_seeds_require": {}, "cluster_seeds_disallow": {("0", "1")}}
        elif seed_mode == "explicit_require":
            kwargs = {"cluster_seeds_require": {"0": "c0", "1": "c0"}}

        with pytest.raises(ValueError, match="precomputed dists"):
            _clusterer(cluster_model=None).predict_from_rust_featurizer(
                {"block": ["0", "1"]},
                featurizer,
                dists={"block": np.zeros((2, 2), dtype=np.float64)},
                **kwargs,
            )


def test_seed_overrides_preserve_existing_pairs_and_add_missing_constraints() -> None:
    merged = model_module._partial_supervision_with_cluster_seed_overrides(
        ["0", "1", "2", "3"],
        {("2", "0"): 42.0},
        cluster_seeds_require={"0": "c0", "1": "c0", "2": "c1", "3": "c1"},
        cluster_seeds_disallow={("1", "2")},
    )

    assert merged == {
        ("2", "0"): 42.0,
        ("0", "3"): LARGE_DISTANCE,
        ("1", "2"): LARGE_DISTANCE,
        ("1", "3"): LARGE_DISTANCE,
        ("0", "1"): 0,
        ("2", "3"): 0,
    }


def test_native_seed_map_is_forwarded_without_python_pair_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def prepared_predict(
        _self: Clusterer,
        _block_dict: dict[str, list[str]],
        _featurizer: object,
        **kwargs: Any,
    ) -> tuple[dict[str, list[str]], None]:
        captured.update(kwargs)
        return {}, None

    monkeypatch.setattr(Clusterer, "_predict_from_prepared_rust_featurizer", prepared_predict)
    featurizer = SimpleNamespace(
        cluster_seeds_require=lambda: [
            ("0", "c0"),
            ("1", "c0"),
            ("2", "c1"),
            ("3", "c1"),
        ]
    )

    _clusterer(cluster_model=None).predict_from_rust_featurizer(
        {"block": ["0", "1", "2", "3"]},
        featurizer,
    )

    assert captured["partial_supervision"] == {}
    assert captured["incremental_dont_use_cluster_seeds"] is False
    assert captured["explicit_cluster_seeds_require"] is None
    assert captured["proxy_dataset"].cluster_seeds_require == {
        "0": "c0",
        "1": "c0",
        "2": "c1",
        "3": "c1",
    }


@pytest.mark.parametrize("fail_nested", [False, True])
def test_rust_prediction_telemetry_isolated_during_nested_request(
    monkeypatch: pytest.MonkeyPatch, fail_nested: bool
) -> None:
    """An interleaved request, including failure, cannot overwrite outer diagnostics."""
    clusterer = _clusterer(cluster_model=None)
    original_attributes = dict(vars(clusterer))
    outer_state = PredictionState()
    nested_state = PredictionState()
    featurizer = SimpleNamespace(signature_ids=lambda: ["0", "1", "2"], name_conflict_facts=lambda: ([], []))

    def make_dists(self: Clusterer, blocks: dict[str, list[str]], native: object, **kwargs: Any):
        state = kwargs["prediction_state"]
        block_key, signatures = next(iter(blocks.items()))
        state.telemetry["rust_featurizer_make_dists"] = {"request_marker": block_key}
        if block_key == "outer":
            try:
                self._predict_from_rust_featurizer(
                    {"nested": ["0", "1", "2"]},
                    native,
                    cluster_seeds_require={},
                    prediction_state=nested_state,
                )
            except RuntimeError as error:
                assert fail_nested
                assert str(error) == "injected nested failure"
        elif fail_nested:
            raise RuntimeError("injected nested failure")
        return {block_key: np.zeros((len(signatures), len(signatures)))}

    monkeypatch.setattr(Clusterer, "_make_distance_matrices_from_verified_rust_featurizer", make_dists)
    monkeypatch.setattr(
        Clusterer, "_cluster_one_block_with_logging", lambda _self, signatures, *_args, **_kwargs: [0] * len(signatures)
    )
    clusters, _ = clusterer._predict_from_rust_featurizer(
        {"outer": ["0", "1"]},
        featurizer,
        cluster_seeds_require={},
        prediction_state=outer_state,
    )
    assert clusters == {"outer_0": ["0", "1"]}
    assert outer_state.telemetry["rust_featurizer_predict"]["make_dists_request_marker"] == "outer"
    assert nested_state.telemetry["rust_featurizer_make_dists"]["request_marker"] == "nested"
    assert vars(clusterer) == original_attributes


def test_classic_prediction_keeps_singletons_in_input_block_order(tmp_path: Path) -> None:
    dataset = build_arrow_training_dataset(build_dummy_dataset("singleton_order"), tmp_path / "arrow")
    clusterer = _clusterer(cluster_model=model_module.FastCluster(eps=0.5))
    clusterer.classifier = constant_distance_classifier(0.2, features=6)
    clusters, _ = clusterer.predict({"first": ["2"], "pair": ["0", "1"], "last": ["3"]}, dataset)
    assert list(clusters.values()) == [["2"], ["0", "1"], ["3"]]


def test_precomputed_prediction_handles_trivial_blocks_and_requires_every_matrix():
    clusterer = _clusterer(cluster_model=None)
    dataset = build_dummy_dataset("precomputed")
    matrices = {"empty": np.empty(0), "singleton": None, "pair": np.asarray([0.2])}
    clusters, returned_matrices = clusterer.predict_helper(
        {"empty": [], "singleton": ["2"], "pair": ["0", "1"]}, dataset, dists=matrices
    )
    assert {frozenset(group) for group in clusters.values()} == {frozenset({"2"}), frozenset({"0", "1"})}
    assert returned_matrices is matrices
    with pytest.raises(KeyError, match="Missing precomputed distance matrix for block"):
        clusterer.predict_helper({"missing": ["0", "1"]}, dataset, dists={})
