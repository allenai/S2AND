from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import s2and.incremental_linking.runtime as runtime_module
from s2and import memory_budget
from s2and.consts import LARGE_DISTANCE, LARGE_INTEGER
from s2and.featurizer import FeaturizationInfo
from s2and.incremental_linking.artifact import load_incremental_linking_artifact, save_incremental_linking_artifact
from s2and.incremental_linking.features import (
    PROMOTED_NON_PAIRWISE_FEATURE_COLUMNS,
    LinkerFeatureMatrix,
    promoted_linker_feature_columns,
)
from s2and.incremental_linking.linker_pairwise import (
    PROMOTED_PAIRWISE_AGG_FEATURE_COLUMNS,
    PROMOTED_PAIRWISE_AGG_FEATURE_INDICES,
    LinkerCandidateBatch,
    promoted_pairwise_aggregate_columns,
)
from s2and.incremental_linking.logistic_gate import (
    build_runtime_logistic_gate_matrix,
    load_logistic_gate_config,
    logistic_gate_config,
    rank_linker_candidates,
)
from s2and.incremental_linking.retrieval import (
    LinkerRetrievalBatch,
    RawArrowPlanBundle,
    build_linker_retrieval_batch_from_raw_plan_bundle,
)
from s2and.incremental_linking.runtime import (
    CandidateBatchPairwiseModelResult,
    _predict_incremental_link_or_abstain_compact,
    _predict_incremental_link_or_abstain_retrieved_candidates,
    compute_candidate_batch_pairwise_model_and_aggregate_stats,
)
from s2and.model import _IncrementalSeedSetup
from tests.helpers import build_arrow_training_dataset, build_dummy_dataset, incremental_seed_setup
from tests.model_helpers import constant_distance_classifier, threshold_distance_classifier
from tests.promoted_linking_helpers import build_tiny_promoted_booster, synthetic_pairwise_bundle_binding
from tests.raw_arrow_helpers import minimal_raw_candidate_plan

runtime_module: Any = runtime_module


class StaticPairwiseStats:
    def __init__(self, row_count: int) -> None:
        self.aggregate_feature_columns = promoted_pairwise_aggregate_columns()
        self._matrix = np.zeros((row_count, len(self.aggregate_feature_columns)), dtype=np.float32)

    def feature_matrix(self) -> np.ndarray:
        return self._matrix


class StaticArtifact:
    def __init__(self, probabilities: np.ndarray, gate_config: dict[str, Any]) -> None:
        self.probabilities = np.asarray(probabilities, dtype=np.float64)
        self.last_num_threads: int | None = None
        self.gate_model = load_logistic_gate_config(gate_config)
        self.feature_columns = promoted_linker_feature_columns()
        self.retrieval_top_k = 25

    def predict_probabilities(
        self,
        matrix: np.ndarray,
        *,
        num_threads: int | None = None,
        max_rows_per_chunk: int | None = None,
    ) -> np.ndarray:
        assert matrix.shape[0] == len(self.probabilities)
        assert max_rows_per_chunk is None or max_rows_per_chunk >= 1
        self.last_num_threads = num_threads
        return self.probabilities


def test_pairwise_model_feature_indices_match_sorted_featurizer_order() -> None:
    featurizer_info = FeaturizationInfo(features_to_use=["year_diff"])
    featurizer_info.features_to_use = ["second", "first"]
    featurizer_info.feature_group_to_index = {"first": [3, 1], "second": [5, 1]}

    assert runtime_module._pairwise_model_feature_indices(featurizer_info) == (1, 3, 5)  # noqa: SLF001


def test_vectorized_top_distances_match_the_per_row_loops_bit_for_bit() -> None:
    rng = np.random.default_rng(7)
    row_count = 300
    top_distances = np.full((row_count, 5), np.inf)
    reference = top_distances.copy()
    for _ in range(8):
        rows = np.sort(rng.choice(row_count, size=120, replace=False))
        # Wide magnitudes expose any change in summation order; ties and
        # non-finite values cover the insertion rules.
        chunk = rng.standard_normal((120, 5)) * 10.0 ** rng.integers(-3, 12, size=(120, 5))
        chunk[:, 1] = chunk[:, 0]
        chunk[rng.random((120, 5)) < 0.3] = np.inf
        chunk[rng.random((120, 5)) < 0.05] = np.nan
        runtime_module._merge_top_distances(top_distances, rows, chunk)
        # The per-row insertion this replaced.
        for row, values in zip(rows, chunk, strict=True):
            for value in values[np.isfinite(values)]:
                reference_row = reference[row]
                if value >= reference_row[-1]:
                    continue
                reference_row[-1] = value
                reference_row.sort()
    assert top_distances.tobytes() == reference.tobytes()

    counts = rng.integers(0, 3, size=row_count).astype(np.uint64)
    sums = rng.random(row_count)
    signals = runtime_module._distance_row_signals(
        counts=counts,
        sums=sums,
        mins=rng.random(row_count),
        top_distances=top_distances,
    )
    expected_mean = np.divide(sums, counts, out=np.full(row_count, np.nan), where=counts > 0)
    np.testing.assert_array_equal(signals["mean_distance"], expected_mean.astype(np.float32))
    for limit, key in ((3, "top3_mean_distance"), (5, "top5_mean_distance")):
        # The float64 means, before the float32 cast hides rounding differences.
        rows, means = runtime_module._leading_finite_means(top_distances, np.arange(row_count), limit)
        expected_means = [float(np.mean(top_distances[row][np.isfinite(top_distances[row])][:limit])) for row in rows]
        assert means.tobytes() == np.asarray(expected_means).tobytes(), limit
        expected = np.full(row_count, np.nan, dtype=np.float32)
        for row in np.flatnonzero(counts > 0):
            finite = top_distances[row][np.isfinite(top_distances[row])]
            if len(finite):
                expected[row] = float(np.mean(finite[:limit]))
        assert signals[key].tobytes() == expected.tobytes(), key


def _minimal_raw_candidate_plan(**overrides: Any) -> dict[str, Any]:
    raw_plan = minimal_raw_candidate_plan(
        row_count=1,
        pair_count=1,
        row_component_keys=["c1"],
        retrieval_scores=np.asarray([0.9], dtype=np.float32),
        right_signature_ids=["s1"],
        component_members={"c1": ["s1"]},
    )
    raw_plan.pop("telemetry")
    raw_plan.update(overrides)
    return raw_plan


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"pair_row_indices": [5]}, "pair_row_indices.*row_count=1"),
        ({"left_signature_indices": [0]}, "legacy numeric pair indices"),
        ({"row_query_signature_indices": [1]}, "row_query_signature_indices.*query_signature_ids length=1"),
        ({"retrieval_ranks": [-1]}, "retrieval_ranks"),
        ({"row_query_year_missing": [-1]}, "row_query_year_missing.*non-0/1"),
        ({"query_views": []}, "query_views length must match query_signature_ids"),
        ({"query_views": ["typo"]}, "Unknown retrieval query_view"),
    ],
)
def test_raw_candidate_plan_rejects_invalid_rows(overrides, message):
    with pytest.raises(ValueError, match=message):
        build_linker_retrieval_batch_from_raw_plan_bundle(
            RawArrowPlanBundle.from_native_mapping(_minimal_raw_candidate_plan(**overrides)),
            signature_id_to_index={"q0": 0, "s1": 1},
        )


def test_constraint_row_signals_summarize_require_and_disallow_labels() -> None:
    candidate_batch = LinkerCandidateBatch(
        row_count=3,
        left_signature_indices=np.asarray([10, 10, 11, 11, 12], dtype=np.uint32),
        right_signature_indices=np.asarray([1, 2, 3, 4, 5], dtype=np.uint32),
        pair_row_indices=np.asarray([0, 0, 1, 1, 2], dtype=np.uint32),
    )
    labels = np.asarray(
        [
            -float(LARGE_INTEGER),
            float(LARGE_DISTANCE - LARGE_INTEGER),
            np.nan,
            float(LARGE_DISTANCE - LARGE_INTEGER),
            float(LARGE_DISTANCE - LARGE_INTEGER),
        ],
        dtype=np.float64,
    )

    signals = runtime_module._constraint_row_signals(candidate_batch, labels)

    np.testing.assert_allclose(signals["constraint_pair_count"], [2.0, 2.0, 1.0])
    np.testing.assert_allclose(signals["constraint_hit_count"], [2.0, 1.0, 1.0])
    np.testing.assert_allclose(signals["constraint_require_count"], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(signals["constraint_disallow_count"], [1.0, 1.0, 1.0])
    np.testing.assert_allclose(signals["constraint_disallow_fraction"], [0.5, 0.5, 1.0])


def test_bulk_distance_overrides_do_not_force_attachment_or_change_pair_labels() -> None:
    candidate_batch = LinkerCandidateBatch(
        row_count=3,
        left_signature_indices=np.asarray([0, 0, 0], dtype=np.uint32),
        right_signature_indices=np.asarray([1, 2, 3], dtype=np.uint32),
        pair_row_indices=np.asarray([0, 1, 2], dtype=np.uint32),
    )
    labels = np.asarray([-LARGE_INTEGER, -LARGE_INTEGER, LARGE_DISTANCE - LARGE_INTEGER], dtype=np.float64)
    original_labels = labels.copy()

    signals = runtime_module._constraint_row_signals(
        candidate_batch,
        labels,
        distance_override_mask=np.asarray([True, False, True]),
    )

    np.testing.assert_array_equal(labels, original_labels)
    np.testing.assert_array_equal(signals["constraint_require_count"], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(signals["constraint_disallow_count"], [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(signals["constraint_hit_count"], [1.0, 1.0, 1.0])


def test_runtime_pair_constraint_features_suppress_orcid_like_training(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, bool] = {}

    def fake_constraint_labels(
        _left: np.ndarray,
        _right: np.ndarray,
        **kwargs: Any,
    ) -> np.ndarray:
        observed["suppress_orcid"] = bool(kwargs["suppress_orcid"])
        return np.asarray([np.nan], dtype=np.float64)

    monkeypatch.setattr(
        runtime_module.feature_port,
        "get_constraint_labels_index_arrays_rust",
        fake_constraint_labels,
    )
    candidate_batch = LinkerCandidateBatch(
        row_count=1,
        left_signature_indices=np.asarray([0], dtype=np.uint32),
        right_signature_indices=np.asarray([1], dtype=np.uint32),
        pair_row_indices=np.asarray([0], dtype=np.uint32),
    )

    labels, _telemetry = runtime_module._resolve_candidate_batch_pair_labels_rust(
        candidate_batch=candidate_batch,
        signature_ids_by_index=("query", "seed"),
        partial_supervision={},
        use_default_constraints_as_supervision=True,
        dont_merge_cluster_seeds=True,
        n_jobs=1,
        featurizer=object(),
    )

    assert observed == {"suppress_orcid": True}
    assert np.isnan(labels[0])


class FakeRuntimeFeaturizer:
    def __init__(self, signature_ids: list[str], *, default_label: float = float("nan")) -> None:
        self._signature_ids = tuple(signature_ids)
        self.default_label = float(default_label)

    def signature_ids(self) -> list[str]:
        return list(self._signature_ids)

    def linker_pair_index_arrays_constraint_labels(
        self,
        left_signature_indices: np.ndarray,
        right_signature_indices: np.ndarray,
        low_value: float,
        high_value: float,
        dont_merge_cluster_seeds: bool,
        incremental_dont_use_cluster_seeds: bool,
        num_threads: int | None,
        suppress_orcid: bool,
        large_integer: float,
    ) -> np.ndarray:
        del (
            right_signature_indices,
            low_value,
            high_value,
            dont_merge_cluster_seeds,
            incremental_dont_use_cluster_seeds,
            num_threads,
            suppress_orcid,
            large_integer,
        )
        return np.full(len(left_signature_indices), self.default_label, dtype=np.float64)


def _python_distance_accumulators(
    *,
    row_indices: np.ndarray,
    row_count: int,
    model_distances: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    counts = np.zeros(int(row_count), dtype=np.uint32)
    sums = np.zeros(int(row_count), dtype=np.float64)
    mins = np.full(int(row_count), np.inf, dtype=np.float64)
    top = np.full((int(row_count), 5), np.inf, dtype=np.float64)
    hard_disallow = 0
    for row_raw, model_distance, label in zip(row_indices, model_distances, labels, strict=True):
        row = int(row_raw)
        value = float(model_distance if np.isnan(label) else label + LARGE_INTEGER)
        if np.isnan(value):
            raise ValueError("pairwise model returned NaN distance")
        counts[row] += 1
        sums[row] += value
        mins[row] = min(mins[row], value)
        if value >= LARGE_DISTANCE:
            hard_disallow += 1
        if value < top[row, -1]:
            top[row, -1] = value
            top[row].sort()
    return counts, sums, mins, top, hard_disallow


class FakeProductionClusterer:
    def __init__(
        self,
        seed_map: dict[str, str],
        recluster_map: dict[str, str] | None = None,
        *,
        default_label: float = float("nan"),
    ) -> None:
        self.seed_map = dict(seed_map)
        self.recluster_map = dict(recluster_map or {})
        self.default_label = float(default_label)
        self.n_jobs = 1
        self.classifier = None
        self.featurizer_info = FeaturizationInfo(features_to_use=["name_similarity"])
        self.nameless_classifier = None
        self.nameless_featurizer_info = None
        self.resolved_pair_ids: list[tuple[str, str]] = []
        self.resolve_incremental_flags: list[bool] = []

    def _build_incremental_seed_setup(
        self,
        _dataset: object,
        _partial_supervision: dict[tuple[str, str], int | float],
        _runtime_context: object,
        total_ram_bytes: int | None = None,
    ) -> _IncrementalSeedSetup:
        del total_ram_bytes
        inverse: dict[str, list[str]] = {}
        for signature_id, cluster_id in self.seed_map.items():
            inverse.setdefault(cluster_id, []).append(signature_id)
        return incremental_seed_setup(dict(self.seed_map), dict(self.recluster_map), inverse, inverse)

    def _resolve_constraint_batch(
        self,
        _dataset: object,
        pair_ids: list[tuple[str, str]],
        partial_supervision: dict[tuple[str, str], int | float],
        runtime_context: object,
        *,
        incremental_dont_use_cluster_seeds: bool,
        constraint_backend: object | None,
    ) -> tuple[list[float], SimpleNamespace]:
        assert runtime_context is not None
        assert incremental_dont_use_cluster_seeds is False
        assert constraint_backend is None
        self.resolved_pair_ids = list(pair_ids)
        self.resolve_incremental_flags.append(bool(incremental_dont_use_cluster_seeds))
        labels: list[float] = []
        partial_hits = 0
        for left, right in pair_ids:
            if (left, right) in partial_supervision:
                labels.append(float(partial_supervision[(left, right)] - LARGE_INTEGER))
                partial_hits += 1
            elif (right, left) in partial_supervision:
                labels.append(float(partial_supervision[(right, left)] - LARGE_INTEGER))
                partial_hits += 1
            else:
                labels.append(float(self.default_label))
        return labels, SimpleNamespace(
            total_pairs=len(pair_ids),
            partial_supervision_hits=partial_hits,
            unresolved_pairs=len(pair_ids) - partial_hits,
            rust_batch_call_count=0,
            api_mode="fake",
            elapsed_seconds=0.0,
        )


def _row_features(retrieval_scores: np.ndarray) -> dict[str, np.ndarray]:
    row_count = len(retrieval_scores)
    row_features = {column: np.zeros(row_count, dtype=np.float32) for column in PROMOTED_NON_PAIRWISE_FEATURE_COLUMNS}
    row_features["min_distance"] = 1.0 - np.asarray(retrieval_scores, dtype=np.float32)
    return row_features


def _row_features_with_telemetry(retrieval_scores: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    return _row_features(retrieval_scores), {
        "generated_family_id_count": 0,
        "generic_family_override_count": 0,
    }


def _promoted_gate_config(score: float = 0.0) -> dict[str, Any]:
    scale = 200.0
    return logistic_gate_config(
        feature_names=("chosen_probability",),
        weights=np.asarray([[-scale, 0.0, scale]], dtype=np.float64),
        bias=np.asarray([scale * float(score), -10.0, -scale * float(score)], dtype=np.float64),
        missing_values=np.asarray([0.0], dtype=np.float64),
        calibration_mode="test",
    )


def _retrieval_batch(
    *,
    row_query_signature_indices: np.ndarray,
    row_component_keys: tuple[str, ...],
    retrieval_ranks: np.ndarray | None = None,
) -> LinkerRetrievalBatch:
    row_count = len(row_query_signature_indices)
    candidate_batch = _row_only_candidate_batch(
        row_query_signature_indices=row_query_signature_indices,
        row_component_keys=row_component_keys,
        retrieval_ranks=retrieval_ranks,
    )
    return LinkerRetrievalBatch(
        candidate_batch=candidate_batch,
        row_signals={
            "retrieval_score": np.linspace(0.1, 0.9, row_count, dtype=np.float32),
            "retrieval_rank": (
                np.arange(1, row_count + 1, dtype=np.float32)
                if retrieval_ranks is None
                else retrieval_ranks.astype(np.float32)
            ),
            "candidate_component_key": np.asarray(row_component_keys, dtype=object),
            "query_view": np.asarray(["initial_only"] * row_count, dtype=object),
            "query_first_token": np.asarray(["alice"] * row_count, dtype=object),
            "first_name_bucket": np.asarray(["multi_letter_first"] * row_count, dtype=object),
        },
    )


def _row_only_candidate_batch(
    *,
    row_query_signature_indices: np.ndarray,
    row_component_keys: tuple[str, ...],
    retrieval_ranks: np.ndarray | None = None,
) -> LinkerCandidateBatch:
    return LinkerCandidateBatch(
        row_count=len(row_query_signature_indices),
        left_signature_indices=np.zeros(0, dtype=np.uint32),
        right_signature_indices=np.zeros(0, dtype=np.uint32),
        pair_row_indices=np.zeros(0, dtype=np.uint32),
        row_query_signature_indices=row_query_signature_indices,
        row_component_keys=row_component_keys,
        retrieval_ranks=retrieval_ranks,
    )


def _empty_feature_matrix(candidate_batch: LinkerCandidateBatch) -> LinkerFeatureMatrix:
    return LinkerFeatureMatrix(
        matrix=np.zeros((candidate_batch.row_count, len(promoted_linker_feature_columns())), dtype=np.float32),
        feature_columns=promoted_linker_feature_columns(),
        candidate_batch=candidate_batch,
        pairwise_stats=StaticPairwiseStats(candidate_batch.row_count),
    )


def _compact_decisions(probabilities, *, gate=0.5, queries=None, row_signals=None, hard_excluded_rows=None):
    """Run the real gate with explicit candidate probabilities and hard evidence."""
    count = len(probabilities)
    batch = _row_only_candidate_batch(
        row_query_signature_indices=np.asarray([10] * count if queries is None else queries, dtype=np.uint32),
        row_component_keys=tuple(f"c{index}" for index in range(count)),
        retrieval_ranks=np.arange(1, count + 1, dtype=np.uint16),
    )
    signals = {"first_name_bucket": np.asarray(["multi_letter_first"] * count, dtype=object)}
    signals.update({name: np.asarray(values, dtype=np.float32) for name, values in (row_signals or {}).items()})
    return _predict_incremental_link_or_abstain_compact(
        StaticArtifact(np.asarray(probabilities), _promoted_gate_config(gate)),
        _empty_feature_matrix(batch),
        row_signals=signals,
        hard_excluded_rows=None if hard_excluded_rows is None else np.asarray(hard_excluded_rows),
    )


def _production_retrieval_batch(
    *,
    row_query_signature_indices: np.ndarray,
    row_component_keys: tuple[str, ...],
    left_signature_indices: np.ndarray | None = None,
    right_signature_indices: np.ndarray | None = None,
    pair_row_indices: np.ndarray | None = None,
) -> LinkerRetrievalBatch:
    row_count = len(row_query_signature_indices)
    left = np.zeros(0, dtype=np.uint32) if left_signature_indices is None else left_signature_indices
    right = np.zeros(0, dtype=np.uint32) if right_signature_indices is None else right_signature_indices
    rows = np.zeros(0, dtype=np.uint32) if pair_row_indices is None else pair_row_indices
    candidate_batch = LinkerCandidateBatch(
        row_count=row_count,
        left_signature_indices=left,
        right_signature_indices=right,
        pair_row_indices=rows,
        row_query_signature_indices=row_query_signature_indices,
        row_component_keys=row_component_keys,
        retrieval_scores=np.ones(row_count, dtype=np.float32),
        retrieval_ranks=np.arange(1, row_count + 1, dtype=np.uint16),
    )
    return LinkerRetrievalBatch(
        candidate_batch=candidate_batch,
        row_signals={
            "retrieval_score": np.ones(row_count, dtype=np.float32),
            "retrieval_rank": np.arange(1, row_count + 1, dtype=np.float32),
            "candidate_component_key": np.asarray(row_component_keys, dtype=object),
            "query_view": np.asarray(["initial_only"] * row_count, dtype=object),
            "query_first_token": np.asarray(["alice"] * row_count, dtype=object),
            "first_name_bucket": np.asarray(["multi_letter_first"] * row_count, dtype=object),
        },
    )


def _fake_pairwise_result(candidate_batch: LinkerCandidateBatch) -> CandidateBatchPairwiseModelResult:
    row_count = candidate_batch.row_count
    return CandidateBatchPairwiseModelResult(
        row_signals={
            "min_distance": np.zeros(row_count, dtype=np.float32),
            "mean_distance": np.zeros(row_count, dtype=np.float32),
            "top3_mean_distance": np.zeros(row_count, dtype=np.float32),
            "top5_mean_distance": np.zeros(row_count, dtype=np.float32),
            "pair_count": np.asarray([candidate_batch.pair_count] * row_count, dtype=np.float32),
        },
        pairwise_stats=StaticPairwiseStats(row_count),
        telemetry={
            "candidate_row_count": row_count,
            "pair_count": candidate_batch.pair_count,
            "chunk_count": 1 if candidate_batch.pair_count else 0,
            "matrix_feature_count": 1,
            "aggregate_feature_count": 1,
            "feature_seconds": 0.0,
            "predict_seconds": 0.0,
            "total_seconds": 0.0,
        },
    )


def test_fused_native_features_scoring_and_constraints(tmp_path, monkeypatch):
    """Missing pairwise values reach the models as NaN, and aggregates skip them."""
    dataset = build_arrow_training_dataset(build_dummy_dataset("fused", name_counts_index=True), tmp_path)
    native = runtime_module.feature_port._get_rust_featurizer(dataset)
    pairs = [(0, 1), (0, 2), (3, 4), (0, 3), (1, 4), (2, 5)]
    rows = np.asarray([0, 0, 1, 2, 2, 2], dtype=np.uint32)
    candidate_batch = LinkerCandidateBatch(
        row_count=4,
        left_signature_indices=np.asarray([left for left, _ in pairs], dtype=np.uint32),
        right_signature_indices=np.asarray([right for _, right in pairs], dtype=np.uint32),
        pair_row_indices=rows,
    )
    labels = np.asarray(
        [np.nan, -LARGE_INTEGER, LARGE_DISTANCE - LARGE_INTEGER, np.nan, LARGE_DISTANCE - LARGE_INTEGER, np.nan],
        dtype=np.float64,
    )
    raw_features = np.asarray(native.featurize_pairs_matrix_indexed(pairs, None, 1))
    assert np.isnan(raw_features[np.isnan(labels), :7]).any()

    main_info = FeaturizationInfo(features_to_use=["name_similarity"])
    nameless_info = FeaturizationInfo(features_to_use=["affiliation_similarity"])

    def scorer_with_missing_branch(info: FeaturizationInfo, distance: float):
        values = raw_features[np.isnan(labels)][:, info.selected_feature_indices()]
        missing = np.flatnonzero(np.isnan(values).any(axis=0))
        if not missing.size:
            return constant_distance_classifier(distance, features=info)
        return threshold_distance_classifier(int(missing[0]), -0.5, at_most=0.9, above=distance, features=info)

    main = scorer_with_missing_branch(main_info, 0.2)
    nameless = scorer_with_missing_branch(nameless_info, 0.6)
    # Observe both native boundaries while still executing their actual implementations.
    monkeypatch.setattr("s2and.thread_config.os.cpu_count", lambda: 5)
    threads = []
    for name in (
        "score_linker_pair_features_and_aggregate_stats_rust",
        "build_linker_pair_distance_accumulators_rust",
    ):
        original = getattr(runtime_module.feature_port, name)

        def record(*args, _original=original, **kwargs):
            threads.append(kwargs["num_threads"])
            return _original(*args, **kwargs)

        monkeypatch.setattr(runtime_module.feature_port, name, record)

    result = compute_candidate_batch_pairwise_model_and_aggregate_stats(
        dataset,
        candidate_batch,
        classifier=main,
        featurizer_info=main_info,
        nameless_classifier=nameless,
        nameless_featurizer_info=nameless_info,
        pair_labels=labels,
        n_jobs=-1,
        featurizer=native,
    )
    assert threads == [5, 5]
    # Dense reduction is an independent oracle for the fused native aggregation.
    aggregate = raw_features[:, PROMOTED_PAIRWISE_AGG_FEATURE_INDICES].copy()
    assert np.isnan(aggregate).any()
    stats = result.pairwise_stats
    assert tuple(stats.aggregate_feature_columns) == tuple(PROMOTED_PAIRWISE_AGG_FEATURE_COLUMNS)
    np.testing.assert_array_equal(stats.counts, [2, 1, 3, 0])
    for row in range(4):
        values = aggregate[rows == row]
        valid = ~np.isnan(values)
        np.testing.assert_array_equal(stats.valid_counts[row], valid.sum(axis=0))
        np.testing.assert_allclose(stats.sums[row], np.nansum(values, axis=0))
        np.testing.assert_allclose(stats.mins[row], np.min(np.where(valid, values, np.inf), axis=0, initial=np.inf))
        np.testing.assert_allclose(stats.maxs[row], np.max(np.where(valid, values, -np.inf), axis=0, initial=-np.inf))
    # Pairs with a missing feature take each scorer's missing branch: (0.9 + 0.6) / 2.
    # Row 3 has no scored pair, so its distance evidence is missing.
    np.testing.assert_allclose(result.row_signals["min_distance"], [0, LARGE_DISTANCE, 0.75, np.nan])
    for signal in ("mean_distance", "top3_mean_distance", "top5_mean_distance"):
        np.testing.assert_allclose(
            result.row_signals[signal], [0.375, LARGE_DISTANCE, (LARGE_DISTANCE + 1.5) / 3, np.nan], rtol=1e-6
        )
    np.testing.assert_array_equal(result.row_signals["pair_count"], [2, 1, 3, 0])
    assert result.telemetry["hard_disallow_distance_pair_count"] == 2
    assert result.telemetry["index_remap_bytes_per_pair"] == 8
    assert result.telemetry["predicted_index_remap_bytes"] == stats.chunk_plan.chunk_pairs * 8


def test_fused_native_aggregates_across_chunks_match_dense_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(memory_budget, "RUST_BATCH_MAX_CHUNK_PAIRS", 2)
    dataset = build_arrow_training_dataset(build_dummy_dataset("fused-chunks", name_counts_index=True), tmp_path)
    native = runtime_module.feature_port._get_rust_featurizer(dataset)
    pairs = [(0, 1), (0, 2), (3, 4), (0, 3), (1, 4), (2, 5)]
    # Row 2 spans all three chunks with different local indices; row 3 is empty.
    rows = np.asarray([2, 0, 2, 1, 2, 2], dtype=np.uint32)
    candidate_batch = LinkerCandidateBatch(
        row_count=4,
        left_signature_indices=np.asarray([left for left, _ in pairs], dtype=np.uint32),
        right_signature_indices=np.asarray([right for _, right in pairs], dtype=np.uint32),
        pair_row_indices=rows,
    )
    labels = np.asarray(
        [np.nan, -LARGE_INTEGER, LARGE_DISTANCE - LARGE_INTEGER, np.nan, LARGE_DISTANCE - LARGE_INTEGER, np.nan],
        dtype=np.float64,
    )
    # The dense feature API and NumPy reductions do not use the fused chunk merge.
    raw_features = np.asarray(native.featurize_pairs_matrix_indexed(pairs, None, 1))
    aggregate = raw_features[:, PROMOTED_PAIRWISE_AGG_FEATURE_INDICES].copy()
    assert np.isnan(aggregate).any()

    result = compute_candidate_batch_pairwise_model_and_aggregate_stats(
        dataset,
        candidate_batch,
        classifier=constant_distance_classifier(0.2, features=6),
        featurizer_info=FeaturizationInfo(features_to_use=["name_similarity"]),
        pair_labels=labels,
        featurizer=native,
    )

    stats = result.pairwise_stats
    assert stats.chunk_plan.chunk_pairs == 2
    assert stats.chunk_count == result.telemetry["chunk_count"] == 3
    assert tuple(stats.aggregate_feature_columns) == tuple(PROMOTED_PAIRWISE_AGG_FEATURE_COLUMNS)
    assert stats.counts.dtype == np.uint64
    assert stats.valid_counts is not None
    assert stats.valid_counts.dtype == np.uint64
    np.testing.assert_array_equal(stats.counts, [1, 1, 4, 0])
    for values in (stats.sums, stats.mins, stats.maxs):
        assert values.dtype == np.float64
    for row in range(4):
        values = aggregate[rows == row]
        valid = ~np.isnan(values)
        np.testing.assert_array_equal(stats.valid_counts[row], valid.sum(axis=0))
        np.testing.assert_allclose(stats.sums[row], np.nansum(values, axis=0, dtype=np.float64))
        np.testing.assert_allclose(stats.mins[row], np.min(np.where(valid, values, np.inf), axis=0, initial=np.inf))
        np.testing.assert_allclose(stats.maxs[row], np.max(np.where(valid, values, -np.inf), axis=0, initial=-np.inf))
    for values in result.row_signals.values():
        assert values.dtype == np.float32
    np.testing.assert_array_equal(result.row_signals["pair_count"], [1, 1, 4, 0])
    # Row 3 has no scored pair, so its distance evidence is missing.
    np.testing.assert_allclose(result.row_signals["min_distance"], [0, 0.2, 0.2, np.nan])
    np.testing.assert_allclose(result.row_signals["top3_mean_distance"], [0, 0.2, (LARGE_DISTANCE + 0.4) / 3, np.nan])
    for signal in ("mean_distance", "top5_mean_distance"):
        np.testing.assert_allclose(result.row_signals[signal], [0, 0.2, (2 * LARGE_DISTANCE + 0.4) / 4, np.nan])
    assert result.telemetry["hard_disallow_distance_pair_count"] == 2


def _native_scorer_on_pairs(native: Any, pairs: list[tuple[int, int]], info: FeaturizationInfo, path: Path, seed: int):
    """A tiny native LightGBM scorer trained on the pairs' own rows, so scores vary across pairs."""
    from lightgbm import LGBMClassifier

    from s2and.production_model import NativeLightGBMBinaryClassifier

    indices = list(runtime_module._pairwise_model_feature_indices(info))
    rows = np.asarray(native.featurize_pairs_matrix_indexed(pairs, indices, 1))
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, size=len(rows))
    labels[0], labels[1] = 0, 1
    model = LGBMClassifier(
        n_estimators=8, num_leaves=4, min_child_samples=2, random_state=seed, n_jobs=1, verbosity=-1
    ).fit(rows, labels)
    model.booster_.save_model(str(path))
    return NativeLightGBMBinaryClassifier(path, n_jobs=1)


@pytest.mark.parametrize(
    ("with_labels", "n_jobs", "with_nameless"),
    [
        (True, 3, True),
        (False, 3, False),
    ],
)
def test_fused_native_linker_scoring_matches_per_pair_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_labels: bool,
    n_jobs: int,
    with_nameless: bool,
) -> None:
    """Fail on any distance, row-signal, or aggregate bit that differs from per-pair scoring."""
    monkeypatch.setattr(memory_budget, "RUST_BATCH_MAX_CHUNK_PAIRS", 700)
    dataset = build_arrow_training_dataset(build_dummy_dataset("fused-native-linker", name_counts_index=True), tmp_path)
    native = runtime_module.feature_port._get_rust_featurizer(dataset)  # noqa: SLF001
    signature_count = len(native.signature_ids())
    pair_count, row_count = 2000, 131
    offsets = np.arange(pair_count, dtype=np.uint32)
    left = offsets % np.uint32(signature_count)
    right = (left + (offsets % np.uint32(max(1, signature_count - 1))) + np.uint32(1)) % np.uint32(signature_count)
    rows = ((offsets * np.uint32(37)) % np.uint32(row_count)).astype(np.uint32)
    candidate_batch = LinkerCandidateBatch(
        row_count=row_count,
        left_signature_indices=left,
        right_signature_indices=right,
        pair_row_indices=rows,
    )
    labels = None
    if with_labels:
        labels = np.full(pair_count, np.nan, dtype=np.float64)
        labels[::31] = -float(LARGE_INTEGER)
        labels[::43] = float(LARGE_DISTANCE - LARGE_INTEGER)
    pairs = list(zip(left.tolist(), right.tolist(), strict=True))
    main_info = FeaturizationInfo(features_to_use=["name_similarity", "affiliation_similarity"])
    nameless_info = FeaturizationInfo(features_to_use=["affiliation_similarity", "year_diff"])
    main = _native_scorer_on_pairs(native, pairs, main_info, tmp_path / "main.txt", 1)
    nameless = _native_scorer_on_pairs(native, pairs, nameless_info, tmp_path / "nameless.txt", 2)
    kwargs = {
        "classifier": main,
        "featurizer_info": main_info,
        "nameless_classifier": nameless if with_nameless else None,
        "nameless_featurizer_info": nameless_info if with_nameless else None,
        "pair_labels": labels,
        "n_jobs": n_jobs,
        "featurizer": native,
    }
    scored_chunks = []
    thread_counts = []
    original = runtime_module.feature_port.score_linker_pair_features_and_aggregate_stats_rust

    def record(*args, **call_kwargs):
        thread_counts.append(call_kwargs["num_threads"])
        chunk = original(*args, **call_kwargs)
        scored_chunks.append(chunk[0])
        return chunk

    monkeypatch.setattr(runtime_module.feature_port, "score_linker_pair_features_and_aggregate_stats_rust", record)
    result = compute_candidate_batch_pairwise_model_and_aggregate_stats(dataset, candidate_batch, **kwargs)
    assert thread_counts == [n_jobs] * 3
    assert result.telemetry["chunk_count"] == 3
    assert result.telemetry["predict_seconds"] == 0.0
    chunk_size = 700
    assert result.pairwise_stats.chunk_plan.chunk_pairs == chunk_size

    def scores(classifier, info: FeaturizationInfo) -> np.ndarray:
        features = native.featurize_pairs_matrix_indexed(pairs, list(info.selected_feature_indices()), 1)
        return 1.0 - classifier.predict_proba_positive(features)

    distances = scores(main, main_info)
    if with_nameless:
        distances = (distances + scores(nameless, nameless_info)) / 2
    if labels is None:
        labels = np.full(pair_count, np.nan)
    distances[~np.isnan(labels)] = 0.0
    np.testing.assert_array_equal(np.concatenate(scored_chunks).view(np.uint64), distances.view(np.uint64))

    aggregate = native.featurize_pairs_matrix_indexed(pairs, list(PROMOTED_PAIRWISE_AGG_FEATURE_INDICES), 1)
    shape = (row_count, aggregate.shape[1])
    valid_counts = np.zeros(shape, dtype=np.uint64)
    sums = np.zeros(shape)
    mins = np.full(shape, np.inf)
    maxs = np.full(shape, -np.inf)
    counts = np.zeros(row_count, dtype=np.uint64)
    distance_sums = np.zeros(row_count)
    distance_mins = np.full(row_count, np.inf)
    top = np.full((row_count, 5), np.inf)
    hard_disallows = 0
    for start in range(0, pair_count, chunk_size):
        chunk = slice(start, start + chunk_size)
        chunk_sums = np.zeros(shape)
        for row, features in zip(rows[chunk], aggregate[chunk], strict=True):
            valid = ~np.isnan(features)
            valid_counts[row, valid] += 1
            chunk_sums[row, valid] += features[valid]
            mins[row, valid] = np.minimum(mins[row, valid], features[valid])
            maxs[row, valid] = np.maximum(maxs[row, valid], features[valid])
        sums += chunk_sums
        chunk_count, chunk_sum, chunk_min, chunk_top, chunk_disallows = _python_distance_accumulators(
            row_indices=rows[chunk], row_count=row_count, model_distances=distances[chunk], labels=labels[chunk]
        )
        counts += chunk_count
        distance_sums += chunk_sum
        distance_mins = np.minimum(distance_mins, chunk_min)
        top = np.sort(np.concatenate((top, chunk_top), axis=1), axis=1)[:, :5]
        hard_disallows += chunk_disallows

    def top_mean(row: np.ndarray, limit: int) -> float:
        finite = row[:limit][np.isfinite(row[:limit])]
        return float(np.cumsum(finite)[-1] / len(finite)) if len(finite) else 1.0

    expected_signals = {
        "min_distance": np.where(counts > 0, distance_mins, 1.0),
        "mean_distance": np.divide(distance_sums, counts, where=counts > 0, out=np.ones(row_count)),
        "top3_mean_distance": np.asarray([top_mean(row, 3) for row in top]),
        "top5_mean_distance": np.asarray([top_mean(row, 5) for row in top]),
        "pair_count": counts,
    }
    assert result.telemetry["hard_disallow_distance_pair_count"] == hard_disallows
    for name, expected in expected_signals.items():
        assert result.row_signals[name].dtype == np.float32
        np.testing.assert_array_equal(
            result.row_signals[name].view(np.uint32), expected.astype(np.float32).view(np.uint32)
        )
    stats = result.pairwise_stats
    np.testing.assert_array_equal(stats.counts, counts)
    np.testing.assert_array_equal(stats.valid_counts, valid_counts)
    for observed, expected in ((stats.sums, sums), (stats.mins, mins), (stats.maxs, maxs)):
        np.testing.assert_array_equal(observed.view(np.uint64), expected.view(np.uint64))
    assert len(np.unique(expected_signals["mean_distance"])) > 10


def test_fused_pairwise_model_rust_distance_accumulator_matches_python_large(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dataset = build_dummy_dataset("dummy_linker_rust_distance_accumulator_parity", name_counts_index=True)
    dataset = build_arrow_training_dataset(dataset, tmp_path)
    rust_featurizer = runtime_module.feature_port._get_rust_featurizer(dataset)  # noqa: SLF001
    signature_count = len(rust_featurizer.signature_ids())
    pair_count = 4096
    row_count = 257
    offsets = np.arange(pair_count, dtype=np.uint32)
    left_indices = offsets % np.uint32(signature_count)
    right_indices = (left_indices + (offsets % np.uint32(max(1, signature_count - 1))) + np.uint32(1)) % np.uint32(
        signature_count
    )
    row_indices = ((offsets * np.uint32(37)) % np.uint32(row_count)).astype(np.uint32)
    candidate_batch = LinkerCandidateBatch(
        row_count=row_count,
        left_signature_indices=left_indices,
        right_signature_indices=right_indices,
        pair_row_indices=row_indices,
    )
    labels = runtime_module.feature_port.get_constraint_labels_index_arrays_rust(
        left_indices,
        right_indices,
        featurizer=rust_featurizer,
        num_threads=2,
    )
    labels = np.asarray(labels, dtype=np.float64)
    labels[::31] = -float(LARGE_INTEGER)
    labels[::43] = float(LARGE_DISTANCE - LARGE_INTEGER)

    common_kwargs = {
        "classifier": threshold_distance_classifier(0, 0.5, at_most=0.2, above=0.8, features=6),
        "featurizer_info": FeaturizationInfo(features_to_use=["name_similarity"]),
        "pair_labels": labels,
        "n_jobs": 2,
        "featurizer": rust_featurizer,
    }
    with monkeypatch.context() as scoped:
        scoped.setattr(
            runtime_module,
            "_accumulate_pairwise_distance_chunk",
            lambda **kwargs: _python_distance_accumulators(
                row_indices=kwargs["row_indices"],
                row_count=kwargs["row_count"],
                model_distances=kwargs["model_distances"],
                labels=kwargs["labels"],
            ),
        )
        python_result = compute_candidate_batch_pairwise_model_and_aggregate_stats(
            dataset,
            candidate_batch,
            **common_kwargs,
        )
    rust_result = compute_candidate_batch_pairwise_model_and_aggregate_stats(
        dataset,
        candidate_batch,
        **common_kwargs,
    )

    for name, expected_values in python_result.row_signals.items():
        np.testing.assert_allclose(rust_result.row_signals[name], expected_values)
    np.testing.assert_array_equal(rust_result.pairwise_stats.counts, python_result.pairwise_stats.counts)
    np.testing.assert_allclose(rust_result.pairwise_stats.sums, python_result.pairwise_stats.sums)
    np.testing.assert_allclose(rust_result.pairwise_stats.mins, python_result.pairwise_stats.mins)
    np.testing.assert_allclose(rust_result.pairwise_stats.maxs, python_result.pairwise_stats.maxs)
    assert (
        rust_result.telemetry["hard_disallow_distance_pair_count"]
        == python_result.telemetry["hard_disallow_distance_pair_count"]
    )


def test_retrieved_candidates_score_a_loaded_artifact_and_record_missing_queries(tmp_path: Path, monkeypatch) -> None:
    booster, _fixture = build_tiny_promoted_booster()
    artifact_dir = tmp_path / "artifact"
    save_incremental_linking_artifact(
        booster,
        artifact_dir,
        gate_config=_promoted_gate_config(0.0),
        target_spec={},
        pairwise_bundle_binding=synthetic_pairwise_bundle_binding(),
    )
    retrieval_batch = _retrieval_batch(
        row_query_signature_indices=np.asarray([10, 10, 11], dtype=np.uint32),
        row_component_keys=("c_low", "c_high", "c_single"),
        retrieval_ranks=np.asarray([2, 1, 1], dtype=np.uint16),
    )
    monkeypatch.setattr(
        runtime_module,
        "build_promoted_non_pairwise_row_features_with_telemetry",
        lambda _batch, _signals, **_kwargs: _row_features_with_telemetry(np.asarray([0.1, 0.9, 0.8], dtype=np.float32)),
    )
    result = _predict_incremental_link_or_abstain_retrieved_candidates(
        load_incremental_linking_artifact(artifact_dir),
        retrieval_batch,
        pairwise_stats=StaticPairwiseStats(row_count=3),
        no_candidate_query_signature_indices=np.asarray([42], dtype=np.uint32),
    )
    assert result.feature_matrix.matrix.shape == (3, len(promoted_linker_feature_columns()))
    assert result.compact_result.probabilities.shape == (3,)
    assert [(d.query_signature_index, d.action, d.component_key) for d in result.compact_result.decisions] == [
        (10, "link", "c_high"),
        (11, "link", "c_single"),
        (42, "abstain", None),
    ]
    assert {
        key: result.telemetry[key]
        for key in (
            "candidate_row_count",
            "no_candidate_query_count",
            "decision_count",
            "link_count",
            "abstain_count",
            "native_scorer_chunk_rows",
            "native_scorer_chunk_count",
        )
    } == {
        "candidate_row_count": 3,
        "no_candidate_query_count": 1,
        "decision_count": 3,
        "link_count": 2,
        "abstain_count": 1,
        "native_scorer_chunk_rows": 3,
        "native_scorer_chunk_count": 1,
    }


def test_compact_logistic_gate_uses_score_margin_and_name_bucket() -> None:
    artifact = StaticArtifact(
        np.asarray([0.60, 0.55, 0.40, 0.40], dtype=np.float64),
        gate_config=logistic_gate_config(
            feature_names=("score_margin", "first_name_bucket_multi_letter_first"),
            weights=np.asarray([[-200.0, 0.0, 200.0], [-10.0, 0.0, 10.0]], dtype=np.float64),
            bias=np.asarray([8.0, -10.0, -8.0], dtype=np.float64),
            missing_values=np.asarray([0.0, 0.0], dtype=np.float64),
            calibration_mode="test",
        ),
    )
    candidate_batch = _row_only_candidate_batch(
        row_query_signature_indices=np.asarray([10, 10, 11, 12], dtype=np.uint32),
        row_component_keys=("c_margin", "c_runner_up", "c_initial", "c_full"),
        retrieval_ranks=np.asarray([1, 2, 1, 1], dtype=np.uint16),
    )
    result = _predict_incremental_link_or_abstain_compact(
        artifact,
        _empty_feature_matrix(candidate_batch),
        row_signals={"first_name_bucket": np.asarray(["single_letter_first"] * 3 + ["multi_letter_first"])},
    )

    assert [(d.action, d.component_key) for d in result.decisions] == [
        ("link", "c_margin"),
        ("abstain", None),
        ("link", "c_full"),
    ]
    assert result.decisions[0].score_margin == pytest.approx(0.05)


def test_compact_name_checks_keep_forced_links_and_reject_incompatible_scored_links():
    result = _compact_decisions(
        [0.95, 0.10, 0.95, 0.10, 0.95],
        queries=[10, 10, 11, 11, 12],
        gate=0.9,
        row_signals={
            "constraint_require_count": [0, 1, 0, 0, 0],
            "orcid_match": [0, 0, 0, 1, 0],
            "constraint_pair_count": [1, 5, 1, 1, 5],
            "constraint_disallow_count": [0, 1, 0, 1, 1],
            "constraint_disallow_fraction": [0.0, 0.2, 0.0, 1.0, 0.2],
            "constraint_name_check_disallow_count": [0, 1, 0, 1, 1],
        },
    )

    for decision, component_key in zip(result.decisions[:2], ["c1", "c3"], strict=True):
        assert (decision.action, decision.component_key) == ("link", component_key)
        assert decision.forced
        assert not decision.name_conflict
        assert decision.score == pytest.approx(0.10)
        assert decision.runner_up_score == pytest.approx(0.95)
        assert decision.score_margin == pytest.approx(-0.85)
    rejected = result.decisions[2]
    assert rejected.action == "abstain"
    assert rejected.name_conflict
    assert rejected.score == pytest.approx(0.95)
    assert result.decision_telemetry["name_check_abstain_count"] == 1


@pytest.mark.parametrize(
    "excluded,message",
    [
        (None, "constraint_require_conflicting_candidate_components"),
        ([True, False], "cluster_seed_disallow_conflicts_with_require_constraint"),
    ],
)
def test_compact_rejects_conflicting_requirements(excluded, message):
    requires = [1, 1] if excluded is None else [1, 0]
    with pytest.raises(ValueError, match=message):
        _compact_decisions(
            [0.95, 0.60],
            hard_excluded_rows=excluded,
            row_signals={"constraint_pair_count": requires, "constraint_require_count": requires},
        )


def test_compact_builds_one_gate_batch_over_eligible_rows(monkeypatch):
    gate_row_counts = []
    original = runtime_module._build_logistic_gate_matrix

    def recording_gate_builder(*args, **kwargs):
        gate_row_counts.append([group.tolist() for group in args[-1].groups])
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime_module, "_build_logistic_gate_matrix", recording_gate_builder)
    result = _compact_decisions(
        [0.95, 0.80, 0.90, 0.10],
        queries=[10, 10, 11, 11],
        row_signals={
            "constraint_pair_count": [1, 1, 1, 1],
            "constraint_disallow_count": [1, 0, 0, 0],
            "constraint_disallow_fraction": [1, 0, 0, 0],
        },
    )
    assert gate_row_counts == [[[1], [2, 3]]]
    assert [decision.component_key for decision in result.decisions] == ["c1", "c2"]
    assert result.decisions[0].score == pytest.approx(0.80)


def test_materialized_pairwise_gate_feature_takes_precedence() -> None:
    name = "pw_max_jaro"
    batch = _row_only_candidate_batch(
        row_query_signature_indices=np.array([10, 10], dtype=np.uint32), row_component_keys=("a", "b")
    )
    gate = logistic_gate_config(
        feature_names=(f"top_raw_{name}",),
        weights=[[0, 0, 12]],
        bias=[0, 0, -4],
        missing_values=[0],
        calibration_mode="test",
    )
    result = _predict_incremental_link_or_abstain_compact(
        StaticArtifact(np.array([0.9, 0.1]), gate),
        LinkerFeatureMatrix(np.array([[1.0], [0.0]]), (name,), batch, StaticPairwiseStats(2)),
        row_signals={name: np.zeros(2)},
        hard_excluded_rows=np.array([False, True]),
    )
    assert result.decisions[0].action == "link"


@pytest.mark.parametrize("branch", ["gate", "orcid", "required", "all_vetoed"])
@pytest.mark.parametrize("batch_has_ranks", [False, True])
def test_retrieval_rank_breaks_ties_in_every_branch(branch: str, batch_has_ranks: bool) -> None:
    batch = _row_only_candidate_batch(
        row_query_signature_indices=np.array([10, 10], dtype=np.uint32),
        row_component_keys=("a", "a" if branch == "required" else "b"),
        retrieval_ranks=np.array([1, 2]) if batch_has_ranks else None,
    )
    signals = {
        "gate": {},
        "orcid": {"orcid_match": [1, 1]},
        "required": {"constraint_require_count": [1, 1]},
        "all_vetoed": {
            "constraint_pair_count": [1, 1],
            "constraint_disallow_count": [1, 1],
            "constraint_disallow_fraction": [1, 1],
        },
    }
    rankings = []
    _predict_incremental_link_or_abstain_compact(
        StaticArtifact(np.array([0.8, 0.8]), _promoted_gate_config()),
        LinkerFeatureMatrix(np.array([[2], [1]]), ("retrieval_rank",), batch),
        row_signals=signals[branch],
        capture_choices=lambda *_args: rankings.append(_args[-1]),
    )
    assert rankings[0].best_rows.tolist() == [0 if batch_has_ranks else 1]


def test_nan_probabilities_rank_last() -> None:
    ranking = rank_linker_candidates([0, 0, 0, 0], [np.nan, -np.inf, 0.9, np.inf])
    assert ranking.all_rows.ranked.tolist() == [3, 2, 1, 0]


def test_component_keys_compare_as_strings() -> None:
    ranking = rank_linker_candidates([0, 0, 0], [0.8, 0.7, 0.6], component_keys=[1, "1", "x"])
    assert ranking.distinct_alternative_rows.tolist() == [2]


def test_rank_rejects_mismatched_component_key_count() -> None:
    with pytest.raises(ValueError, match="component_keys must have row_count=2, got 1"):
        rank_linker_candidates([0, 0], [0.8, 0.7], component_keys=["a"])


def test_filtered_gate_rejects_malformed_row_signal() -> None:
    with pytest.raises(ValueError, match=r"row signal 'unused' must be 1D with row_count=2, got \(2, 1\)"):
        _compact_decisions([0.9, 0.1], row_signals={"unused": [[1], [2]]}, hard_excluded_rows=[False, True])


def test_filtered_gate_rejects_selected_stats_only_aggregate() -> None:
    name = "pw_max_jaro"
    batch = _row_only_candidate_batch(
        row_query_signature_indices=np.array([10, 10], dtype=np.uint32), row_component_keys=("a", "b")
    )
    gate = logistic_gate_config(
        feature_names=(f"top_raw_{name}",),
        weights=[[0, 0, 12]],
        bias=[0, 0, -4],
        missing_values=[0],
        calibration_mode="test",
    )
    with pytest.raises(ValueError, match=f"logistic gate selected feature sources are missing: 'top_raw_{name}'"):
        _predict_incremental_link_or_abstain_compact(
            StaticArtifact(np.array([0.9, 0.1]), gate),
            LinkerFeatureMatrix(np.empty((2, 0)), (), batch, StaticPairwiseStats(2)),
            hard_excluded_rows=np.array([False, True]),
        )


def test_compact_rejects_missing_gate_feature_source() -> None:
    config = logistic_gate_config(
        feature_names=("top_raw_retrieval_score",),
        weights=[[0, 0, 0]],
        bias=[0, 0, 0],
        missing_values=[0],
        calibration_mode="test",
    )
    batch = _row_only_candidate_batch(
        row_query_signature_indices=np.array([10], dtype=np.uint32), row_component_keys=("c1",)
    )
    with pytest.raises(ValueError, match="'top_raw_retrieval_score' requires 'retrieval_score'"):
        _predict_incremental_link_or_abstain_compact(
            StaticArtifact(np.array([0.8]), config), _empty_feature_matrix(batch)
        )


def test_runtime_orcid_force_link_policy_is_independent_of_model_features(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = StaticArtifact(
        np.asarray([0.95, 0.10], dtype=np.float64),
        gate_config=_promoted_gate_config(0.99),
    )
    retrieval_batch = _retrieval_batch(
        row_query_signature_indices=np.asarray([10, 10], dtype=np.uint32),
        row_component_keys=("non_orcid_high_score", "orcid_low_score"),
        retrieval_ranks=np.asarray([1, 2], dtype=np.uint16),
    )
    retrieval_batch.row_signals["orcid_match"] = np.asarray([0, 1], dtype=np.uint8)
    monkeypatch.setattr(
        runtime_module,
        "build_promoted_non_pairwise_row_features_with_telemetry",
        lambda _candidate_batch, _row_signals, **_kwargs: _row_features_with_telemetry(
            np.asarray([0.95, 0.10], dtype=np.float32)
        ),
    )

    force_enabled = _predict_incremental_link_or_abstain_retrieved_candidates(
        artifact,
        retrieval_batch,
        pairwise_stats=StaticPairwiseStats(row_count=2),
        orcid_force_link_enabled=True,
    )
    force_disabled = _predict_incremental_link_or_abstain_retrieved_candidates(
        artifact,
        retrieval_batch,
        pairwise_stats=StaticPairwiseStats(row_count=2),
        orcid_force_link_enabled=False,
    )

    assert force_enabled.compact_result.decisions[0].component_key == "orcid_low_score"
    assert force_disabled.compact_result.decisions[0].action == "abstain"


def test_constraint_disallow_veto_policy_pins_two_pair_half_disallow_fall_through() -> None:
    """Pin the intentional veto policy shape.

    Veto fires on unanimous disallow evidence (any sample size) or >=80% with
    pair_count >= 3. The 2-pair/1-disallow case (50%) deliberately falls
    through to the model score: derived constraint disallows are noisy
    evidence, and vetoing at 50% for n=2 while requiring 80% for n>=3 would be
    non-monotonic strictness. Request-level hard disallows are enforced by
    candidate exclusion upstream, not by this veto layer.
    """

    row_signals = {
        "constraint_pair_count": np.asarray([1.0, 2.0, 2.0, 3.0, 3.0, 5.0], dtype=np.float32),
        "constraint_disallow_count": np.asarray([1.0, 1.0, 2.0, 2.0, 3.0, 4.0], dtype=np.float32),
        "constraint_disallow_fraction": np.asarray([1.0, 0.5, 1.0, 2.0 / 3.0, 1.0, 0.8], dtype=np.float32),
    }

    veto = runtime_module._constraint_disallow_veto_signal(row_signals, 6)

    assert veto is not None
    assert veto.tolist() == [True, False, True, False, True, True]


def test_compact_hard_exclusion_beats_orcid_and_abstains_when_no_candidates_remain():
    result = _compact_decisions(
        [0.95, 0.60, 0.95, 0.80, 0.95, 0.80],
        queries=[10, 10, 11, 11, 12, 12],
        row_signals={
            "orcid_match": [1, 0, 0, 0, 0, 0],
            "constraint_pair_count": [1] * 6,
            "constraint_disallow_count": [0, 0, 0, 0, 1, 1],
            "constraint_disallow_fraction": [0, 0, 0, 0, 1, 1],
        },
        hard_excluded_rows=[True, False, True, True, False, False],
    )
    assert [(d.action, d.component_key, d.row_index) for d in result.decisions] == [
        ("link", "c1", 1),
        ("abstain", None, None),
        ("abstain", None, None),
    ]
    assert result.decisions[1].score is None
    assert result.decision_telemetry["cluster_seed_disallow_excluded_row_count"] == 3
    assert result.decision_telemetry["cluster_seed_disallow_excluded_query_count"] == 2


def test_cluster_seed_disallow_excluded_rows_builds_query_component_mask() -> None:
    candidate_batch = _row_only_candidate_batch(
        row_query_signature_indices=np.asarray([0, 0, 1], dtype=np.uint32),
        row_component_keys=("c1", "c2", "c1"),
    )
    signature_id_to_index = {"q1": 0, "q2": 1}

    mask = runtime_module._cluster_seed_disallow_excluded_rows(
        candidate_batch,
        signature_id_to_index=signature_id_to_index,
        excluded_components_by_query_id={"q1": {"c1"}, "unknown_query": {"c1"}, "q2": set()},
    )

    assert mask is not None
    # Only q1's rows in c1 are excluded; q2's c1 row is untouched.
    assert mask.tolist() == [True, False, False]

    no_match = runtime_module._cluster_seed_disallow_excluded_rows(
        candidate_batch,
        signature_id_to_index=signature_id_to_index,
        excluded_components_by_query_id={"q1": {"c_absent"}},
    )
    assert no_match is None


def test_query_disallow_partner_ids_collects_query_pairs_from_both_channels() -> None:
    import s2and.incremental_linking.production as production_module

    partners = production_module._query_disallow_partner_ids(
        ["q1", "q2", "q3"],
        {("q1", "q2"), ("q1", "seed9"), ("q3", "q3")},
        {
            ("q2", "q3"): float(LARGE_DISTANCE),  # disallow between two queries
            ("q1", "q3"): 0.0,  # require pair: not a disallow, ignored here
            ("q2", "seed9"): float(LARGE_DISTANCE),  # query-vs-seed: planner-enforced
        },
    )

    assert partners == {"q1": {"q2"}, "q2": {"q1", "q3"}, "q3": {"q2"}}


def test_private_retrieved_candidate_slice_returns_no_candidate_abstains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = StaticArtifact(np.asarray([], dtype=np.float64), gate_config=_promoted_gate_config(0.0))
    retrieval_batch = _retrieval_batch(
        row_query_signature_indices=np.asarray([], dtype=np.uint32),
        row_component_keys=(),
    )
    monkeypatch.setattr(
        runtime_module,
        "build_promoted_non_pairwise_row_features_with_telemetry",
        lambda _candidate_batch, _row_signals, **_kwargs: _row_features_with_telemetry(
            np.asarray([], dtype=np.float32)
        ),
    )

    result = _predict_incremental_link_or_abstain_retrieved_candidates(
        artifact,
        retrieval_batch,
        pairwise_stats=StaticPairwiseStats(row_count=0),
        no_candidate_query_signature_indices=np.asarray([42], dtype=np.uint32),
    )

    assert len(result.compact_result.probabilities) == 0
    assert result.compact_result.decisions[0].query_signature_index == 42
    assert result.compact_result.decisions[0].action == "abstain"
    assert result.telemetry["no_candidate_query_count"] == 1


def test_private_retrieved_candidate_slice_rejects_partial_supervision() -> None:
    artifact = StaticArtifact(np.asarray([], dtype=np.float64), gate_config=_promoted_gate_config(0.0))
    retrieval_batch = _retrieval_batch(
        row_query_signature_indices=np.asarray([], dtype=np.uint32),
        row_component_keys=(),
    )

    with pytest.raises(NotImplementedError, match="partial supervision"):
        _predict_incremental_link_or_abstain_retrieved_candidates(
            artifact,
            retrieval_batch,
            pairwise_stats=StaticPairwiseStats(row_count=0),
            partial_supervision={("q", "m"): "require"},
        )


def test_empty_authoritative_query_author_signal_needs_no_extra_signals() -> None:
    retrieval_batch = _production_retrieval_batch(
        row_query_signature_indices=np.zeros(0, dtype=np.uint32),
        row_component_keys=(),
    )
    retrieval_batch.row_signals["query_author"] = np.asarray([], dtype=object)
    assert (
        runtime_module._production_query_author_row_signals(
            retrieval_batch,
            query_signature_id_by_index={0: "q1"},
            query_by_signature_id=None,
        )
        == {}
    )


def test_query_author_row_signal_rejects_malformed_shape() -> None:
    retrieval_batch = _production_retrieval_batch(
        row_query_signature_indices=np.asarray([0], dtype=np.uint32),
        row_component_keys=("c1",),
    )
    retrieval_batch.row_signals["query_author"] = np.asarray([["Ada Lovelace"]], dtype=object)
    with pytest.raises(ValueError, match=r"query_author row signal must have shape \(1,\)"):
        runtime_module._production_query_author_row_signals(
            retrieval_batch,
            query_signature_id_by_index={0: "q1"},
            query_by_signature_id=None,
        )


def test_query_author_row_signal_requires_authority_without_query_objects() -> None:
    retrieval_batch = _production_retrieval_batch(
        row_query_signature_indices=np.asarray([0], dtype=np.uint32),
        row_component_keys=("c1",),
    )
    with pytest.raises(ValueError, match="query_author row signal is required when queries are not provided"):
        runtime_module._production_query_author_row_signals(
            retrieval_batch,
            query_signature_id_by_index={0: "q1"},
            query_by_signature_id=None,
        )


@pytest.mark.parametrize(
    ("author", "expected_action", "author_source"),
    [
        ("Ada Lovelace", "link", "authoritative_with_queries"),
        ("A", "abstain", "fallback"),
        ("", "abstain", "authoritative"),
    ],
)
def test_from_retrieval_preserves_author_dependent_gate_decisions(
    monkeypatch: pytest.MonkeyPatch, author: str, expected_action: str, author_source: str
) -> None:
    bundle = RawArrowPlanBundle.from_native_mapping(_minimal_raw_candidate_plan(query_authors=[author]))
    retrieval_batch = build_linker_retrieval_batch_from_raw_plan_bundle(bundle)
    query_kwargs: dict[str, Any] = {}
    if author_source == "fallback":
        del retrieval_batch.row_signals["query_author"]
        query_kwargs["queries"] = [SimpleNamespace(author_info_first=author)]
    elif author_source == "authoritative_with_queries":
        query_kwargs["queries"] = [SimpleNamespace(query_author="Ignored Author")]
    artifact = StaticArtifact(
        np.asarray([0.9]),
        logistic_gate_config(
            feature_names=("top_meta_query_author_len",),
            weights=[[-1.0, 0.0, 1.0]],
            bias=[5.0, -10.0, -5.0],
            missing_values=[0.0],
            calibration_mode="test",
        ),
    )
    monkeypatch.setattr(
        runtime_module,
        "compute_candidate_batch_pairwise_model_and_aggregate_stats",
        lambda _dataset, candidate_batch, **_kwargs: _fake_pairwise_result(candidate_batch),
    )
    result = runtime_module._predict_incremental_link_or_abstain_production_from_retrieval_private(
        FakeProductionClusterer({"s1": "c1"}),
        artifact,
        featurizer=FakeRuntimeFeaturizer(["q0", "s1"]),
        retrieval_batch=retrieval_batch,
        query_signature_ids=["q0"],
        cluster_seeds_require={"s1": "c1"},
        **query_kwargs,
    )
    assert result.compact_result.decisions[0].action == expected_action
    assert result.linked_signature_clusters == ({"q0": "c1"} if expected_action == "link" else {})
    assert result.compact_result.probabilities.tolist() == [0.9]
    gate_matrix, _ = build_runtime_logistic_gate_matrix(
        artifact.gate_model,
        result.feature_matrix,
        result.compact_result.probabilities,
        row_signals={**retrieval_batch.row_signals, **result.decision_row_signals},
    )
    assert gate_matrix.tolist() == [[len(author)]]


def test_from_retrieval_rejects_mismatched_query_object_count() -> None:
    with pytest.raises(ValueError, match="queries and query_signature_ids must have equal length: 0 != 1"):
        runtime_module._predict_incremental_link_or_abstain_production_from_retrieval_private(
            FakeProductionClusterer({"s1": "c1"}),
            StaticArtifact(np.asarray([]), _promoted_gate_config()),
            featurizer=FakeRuntimeFeaturizer(["q1", "s1"]),
            retrieval_batch=_production_retrieval_batch(
                row_query_signature_indices=np.asarray([], dtype=np.uint32), row_component_keys=()
            ),
            queries=[],
            query_signature_ids=["q1"],
            cluster_seeds_require={"s1": "c1"},
        )


def test_query_author_for_gate_fallback_includes_full_signature_name() -> None:
    query = SimpleNamespace(
        query_author="",
        author_info_first="Ada",
        author_info_middle="Byron",
        author_info_last="Lovelace",
        author_info_suffix="PhD",
    )

    assert runtime_module._query_author_for_gate(query) == "Ada Byron Lovelace PhD"


def test_from_retrieval_validates_partial_supervision_against_full_seed_map() -> None:
    featurizer = FakeRuntimeFeaturizer(["q1", "s1", "s2"])
    clusterer = FakeProductionClusterer({"s1": "c1"})
    artifact = StaticArtifact(np.asarray([], dtype=np.float64), gate_config=_promoted_gate_config(0.0))
    retrieval_batch = _production_retrieval_batch(
        row_query_signature_indices=np.asarray([], dtype=np.uint32),
        row_component_keys=(),
    )

    with pytest.raises(ValueError, match="partial_supervision_require_outside_retrieval_window"):
        runtime_module._predict_incremental_link_or_abstain_production_from_retrieval_private(  # noqa: SLF001
            clusterer,
            artifact,
            featurizer=featurizer,
            retrieval_batch=retrieval_batch,
            queries=[object()],
            query_signature_ids=["q1"],
            partial_supervision={("q1", "s2"): 0},
            cluster_seeds_require={"s1": "c1"},
            partial_supervision_seed_signature_to_component={"s1": "c1", "s2": "c2"},
        )


def test_from_retrieval_records_artifact_retrieval_top_k_when_not_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    featurizer = FakeRuntimeFeaturizer(["q1", "s1"])
    clusterer = FakeProductionClusterer({"s1": "c1"})
    artifact = StaticArtifact(np.asarray([0.9], dtype=np.float64), gate_config=_promoted_gate_config(0.0))
    artifact.retrieval_top_k = 37
    retrieval_batch = _production_retrieval_batch(
        row_query_signature_indices=np.asarray([0], dtype=np.uint32),
        row_component_keys=("c1",),
        left_signature_indices=np.asarray([0], dtype=np.uint32),
        right_signature_indices=np.asarray([1], dtype=np.uint32),
        pair_row_indices=np.asarray([0], dtype=np.uint32),
    )
    assert retrieval_batch.candidate_batch.pair_count == 1

    def fail_candidate_pair_ids(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("pair ids should not be materialized when partial_supervision is empty")

    monkeypatch.setattr(runtime_module, "_candidate_pair_ids", fail_candidate_pair_ids)
    monkeypatch.setattr(
        runtime_module,
        "compute_candidate_batch_pairwise_model_and_aggregate_stats",
        lambda _dataset, candidate_batch, **_kwargs: _fake_pairwise_result(candidate_batch),
    )
    monkeypatch.setattr(
        runtime_module,
        "build_promoted_non_pairwise_row_features_with_telemetry",
        lambda _candidate_batch, _row_signals, **_kwargs: _row_features_with_telemetry(
            np.asarray([0.9], dtype=np.float32)
        ),
    )

    result = runtime_module._predict_incremental_link_or_abstain_production_from_retrieval_private(  # noqa: SLF001
        clusterer,
        artifact,
        featurizer=featurizer,
        retrieval_batch=retrieval_batch,
        queries=[object()],
        query_signature_ids=["q1"],
        partial_supervision=None,
        cluster_seeds_require={"s1": "c1"},
    )

    assert result.telemetry["retrieval_top_k"] == 37
    assert result.telemetry["partial_supervision_pair_count"] == 0
    assert result.telemetry["candidate_row_count"] == 1


_DISALLOW_LABEL = float(LARGE_DISTANCE - LARGE_INTEGER)


def test_constraint_row_signals_count_only_checked_name_conflicts() -> None:
    candidate_batch = LinkerCandidateBatch(
        row_count=2,
        left_signature_indices=np.asarray([0, 0, 0, 0], dtype=np.uint32),
        right_signature_indices=np.asarray([1, 2, 3, 4], dtype=np.uint32),
        pair_row_indices=np.asarray([0, 0, 1, 1], dtype=np.uint32),
    )
    labels = np.asarray([_DISALLOW_LABEL, np.nan, _DISALLOW_LABEL, _DISALLOW_LABEL], dtype=np.float64)

    signals = runtime_module._constraint_row_signals(
        candidate_batch, labels, name_check_pair_mask=np.asarray([False, True, True, False])
    )

    np.testing.assert_array_equal(signals["constraint_disallow_count"], [1.0, 2.0])
    np.testing.assert_array_equal(signals["constraint_name_check_disallow_count"], [0.0, 1.0])
    assert "constraint_name_check_disallow_count" not in runtime_module._constraint_row_signals(candidate_batch, labels)


@pytest.mark.parametrize(
    ("exempt", "conflicting_member", "expected_action"),
    [
        (None, "s1", "link"),
        (frozenset({"s1"}), "s1", "link"),
        (frozenset(), "s1", "abstain"),
        (frozenset({"s1"}), "s2", "abstain"),
    ],
    ids=["check-off", "required-seed-member-skipped", "member-checked", "non-seed-member-checked"],
)
def test_from_retrieval_name_check_skips_required_seed_members(
    monkeypatch: pytest.MonkeyPatch,
    exempt: frozenset[str] | None,
    conflicting_member: str,
    expected_action: str,
) -> None:
    members = ["s1", "s2", "s3"]
    retrieval_batch = _production_retrieval_batch(
        row_query_signature_indices=np.asarray([0], dtype=np.uint32),
        row_component_keys=("c1",),
        left_signature_indices=np.asarray([0, 0, 0], dtype=np.uint32),
        right_signature_indices=np.asarray([1, 2, 3], dtype=np.uint32),
        pair_row_indices=np.asarray([0, 0, 0], dtype=np.uint32),
    )
    labels = np.full(3, np.nan, dtype=np.float64)
    labels[members.index(conflicting_member)] = _DISALLOW_LABEL
    monkeypatch.setattr(
        runtime_module,
        "_resolve_candidate_batch_pair_labels_rust",
        lambda **_kwargs: (labels.copy(), SimpleNamespace(total_pairs=3)),
    )
    monkeypatch.setattr(
        runtime_module,
        "compute_candidate_batch_pairwise_model_and_aggregate_stats",
        lambda _dataset, candidate_batch, **_kwargs: _fake_pairwise_result(candidate_batch),
    )
    monkeypatch.setattr(
        runtime_module,
        "build_promoted_non_pairwise_row_features_with_telemetry",
        lambda _candidate_batch, _row_signals, **_kwargs: _row_features_with_telemetry(
            np.asarray([0.9], dtype=np.float32)
        ),
    )
    seeds = dict.fromkeys(members, "c1")

    result = runtime_module._predict_incremental_link_or_abstain_production_from_retrieval_private(  # noqa: SLF001
        FakeProductionClusterer(seeds),
        StaticArtifact(np.asarray([0.9], dtype=np.float64), gate_config=_promoted_gate_config(0.0)),
        featurizer=FakeRuntimeFeaturizer(["q1", *members]),
        retrieval_batch=retrieval_batch,
        queries=[object()],
        query_signature_ids=["q1"],
        cluster_seeds_require=seeds,
        name_check_exempt_signature_ids=exempt,
    )

    # One disallow in three pairs stays below the share veto in every case.
    assert result.compact_result.decisions[0].action == expected_action
    assert ("constraint_name_check_disallow_count" in result.decision_row_signals) == (exempt is not None)


def test_supervised_candidate_pairs_match_the_per_pair_string_path() -> None:
    # The indexed lookup replaces per-pair id tuples; it must give the same
    # distance-override mask and the same window membership answers.
    rng = np.random.default_rng(0)
    signature_ids = tuple(f"s{index}" for index in range(40))
    pair_count = 300
    left = rng.integers(0, len(signature_ids), pair_count).astype(np.uint32)
    right = rng.integers(0, len(signature_ids), pair_count).astype(np.uint32)
    candidate_batch = LinkerCandidateBatch(
        row_count=1,
        left_signature_indices=left,
        right_signature_indices=right,
        pair_row_indices=np.zeros(pair_count, dtype=np.uint32),
    )
    supervision: dict[tuple[str, str], int | float] = {}
    for _ in range(25):
        a, b = rng.integers(0, len(signature_ids) + 5, 2)
        # Ids beyond the featurizer's are supervision the batch cannot contain.
        supervision[(f"s{a}", f"s{b}")] = float(rng.choice([0.0, LARGE_DISTANCE]))
    for index in rng.integers(0, pair_count, 6):
        supervision[(signature_ids[int(right[index])], signature_ids[int(left[index])])] = 0.0
    signature_id_to_index = {signature_id: index for index, signature_id in enumerate(signature_ids)}

    mask, inside = runtime_module._supervised_candidate_pairs(  # noqa: SLF001
        supervision, signature_id_to_index, candidate_batch
    )

    pair_ids = runtime_module._candidate_pair_ids(signature_ids, candidate_batch)  # noqa: SLF001
    expected_mask = [
        runtime_module._partial_supervision_distance(supervision, a, b) is not None  # noqa: SLF001
        for a, b in pair_ids
    ]
    assert mask.tolist() == expected_mask
    all_pairs = {pair for a, b in pair_ids for pair in ((a, b), (b, a))}
    for a, b in supervision:
        assert ((a, b) in inside) == ((a, b) in all_pairs)
        assert ((b, a) in inside) == ((b, a) in all_pairs)


@pytest.mark.parametrize("case", range(6))
def test_gate_decision_is_independent_of_other_rows(case: int) -> None:
    fixture = Path(__file__).parent / "fixtures" / "linker_gate_rounding.json"
    replay = json.loads(fixture.read_text(encoding="utf-8"))[case]
    config = replay["gate_config"]
    gate = load_logistic_gate_config(config)
    features = np.asarray(replay["features"])
    matrix = np.stack([features, features * 0.5, features * 2])
    expected = gate.predict_link(matrix[:1])[0]
    assert gate.predict_link(matrix)[0] == expected
    assert gate.predict_link(matrix[[2, 0, 1]])[1] == expected
    np.testing.assert_array_equal(gate.predict_proba(matrix)[0], gate.predict_proba(matrix[:1])[0])

    values = dict(zip(config["feature_names"], features, strict=True))
    top = values["chosen_probability"]
    runner = values["second_probability"]
    third = values["prob_third"]
    scores = np.array([top, runner, third, third / 2, 0.31, 0.56, 0.19])
    queries = np.array([10, 10, 10, 10, 11, 11, 12], dtype=np.uint32)
    keys = tuple(f"c{i}" for i in range(len(scores)))
    signals = {
        "query_view": np.full(len(scores), "initial_only" if values.get("query_view_initial_only") else "full"),
        "min_distance": np.full(len(scores), values.get("top_raw_min_distance", 0.0)),
        "top5_mean_distance": np.full(len(scores), values.get("top_raw_top5_mean_distance", 0.0)),
    }

    def predict(indices: list[int], exclude: int = -1) -> tuple:
        batch = _row_only_candidate_batch(
            row_query_signature_indices=queries[indices],
            row_component_keys=tuple(keys[i] for i in indices),
            retrieval_ranks=np.asarray(indices, dtype=np.uint16) + 1,
        )
        result = _predict_incremental_link_or_abstain_compact(
            StaticArtifact(scores[indices], config),
            _empty_feature_matrix(batch),
            row_signals={name: values[indices] for name, values in signals.items()},
            hard_excluded_rows=np.asarray(indices) == exclude,
        )
        decision = next(item for item in result.decisions if item.query_signature_index == 10)
        return decision.action, decision.component_key, decision.score, decision.runner_up_score, decision.score_margin

    alone = predict([0, 1, 2, 3])
    assert alone[0] == ("link" if expected else "abstain")
    assert predict(list(range(7))) == alone
    assert predict([4, 3, 6, 1, 2, 5, 0]) == alone
    assert predict(list(range(7)), exclude=3) == alone
    assert predict(list(range(7)), exclude=4) == alone


def test_gate_abstains_on_equal_expected_costs() -> None:
    config = logistic_gate_config(
        feature_names=("chosen_probability",),
        weights=[[0, 0, 0]],
        bias=[0, 0, 0],
        missing_values=[0],
        calibration_mode="test",
        error_weights={"false_abstain": 1, "false_link": 2, "wrong_candidate_link": 0},
    )
    gate = load_logistic_gate_config(config)
    assert gate.predict_link(np.array([[0.7], [0.1]])).tolist() == [False, False]


def test_gate_adds_bias_after_summing_in_feature_order() -> None:
    config = logistic_gate_config(
        feature_names=("chosen_probability", "second_probability", "score_margin"),
        weights=[[0, 0, 1e16], [0, 0, 1], [0, 0, -1e16]],
        bias=[0, 0, 1],
        missing_values=[0, 0, 0],
        calibration_mode="test",
    )
    p0, p1, p2 = load_logistic_gate_config(config).predict_proba(np.ones((1, 3)))[0]
    assert p0 == p1
    assert p2 / p0 == pytest.approx(np.e)


@pytest.mark.parametrize("batch_index", [0, 1])
def test_frozen_linker_decisions_match_baseline(batch_index: int) -> None:
    fixture = Path(__file__).parent / "fixtures" / "linker_decision_baseline.json"
    replay = json.loads(fixture.read_text(encoding="utf-8"))[batch_index]
    groups = replay["groups"]
    rows = [row for group in groups for row in group["rows"]]
    scores, ranks, keys, required, orcid, vetoed, conflict, excluded, initial, distances = zip(*rows, strict=True)
    lengths = [len(group["rows"]) for group in groups]
    batch = _row_only_candidate_batch(
        row_query_signature_indices=np.repeat(
            np.asarray([group["query"] for group in groups], dtype=np.uint32), lengths
        ),
        row_component_keys=keys,
        retrieval_ranks=np.asarray(ranks, dtype=np.uint16),
    )
    signals = {
        "query_view": np.where(initial, "initial_only", "full"),
        "min_distance": np.asarray(distances),
        "top5_mean_distance": np.asarray(distances),
        "constraint_require_count": np.asarray(required),
        "orcid_match": np.asarray(orcid),
        "constraint_pair_count": np.ones(len(rows)),
        "constraint_disallow_count": np.asarray(vetoed),
        "constraint_disallow_fraction": np.asarray(vetoed),
        "constraint_name_check_disallow_count": np.asarray(conflict),
    }
    captured = []
    result = _predict_incremental_link_or_abstain_compact(
        StaticArtifact(np.asarray(scores), replay["gate_config"]),
        _empty_feature_matrix(batch),
        row_signals=signals,
        hard_excluded_rows=np.asarray(excluded, dtype=bool),
        capture_choices=lambda *args: captured.append(args[-1]),
    )
    (ranking,) = captured
    for i, (group, decision) in enumerate(zip(groups, result.decisions, strict=True)):
        assert decision.query_signature_index == group["query"]
        start = ranking.all_rows.offsets[i]
        eligible = ranking.eligible_rows.rows[slice(*ranking.eligible_rows.offsets[i : i + 2])]
        assert (eligible - start).tolist() == group["eligible"], group["case"]
        # The fixture writer checked this best-row index against the parent's winner before storing it.
        row, runner = ranking.best_rows[i], ranking.runner_up_rows[i]
        actual = [
            decision.action,
            decision.component_key,
            decision.score,
            decision.runner_up_score,
            decision.score_margin,
            decision.forced,
            decision.name_conflict,
            int(row - start) if row >= 0 else -1,
            int(runner - start) if runner >= 0 else -1,
        ]
        assert actual == group["expected"], group["case"]
