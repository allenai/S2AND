from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from s2and.incremental_linking.linker_pairwise import LinkerCandidateBatch
from s2and.incremental_linking.row_features import (
    build_promoted_non_pairwise_row_features,
    build_promoted_non_pairwise_row_features_with_telemetry,
)
from s2and.runtime import load_s2and_rust_extension

s2and_rust = load_s2and_rust_extension()
FROZEN_ROW_FEATURES = Path(__file__).parent / "fixtures" / "linker_row_features_reference.json"


def _base_row_signals(row_count: int) -> dict[str, object]:
    return {
        "candidate_component_key": np.asarray([f"c{index}" for index in range(row_count)], dtype=object),
        "cluster_size": np.asarray([4.0] * row_count, dtype=np.float32),
        "named_signature_count": np.asarray([4.0] * row_count, dtype=np.float32),
        "dominant_first_name": np.asarray(["alice"] * row_count, dtype=object),
        "candidate_year_min": np.asarray([2010] * row_count, dtype=np.float32),
        "candidate_year_max": np.asarray([2015] * row_count, dtype=np.float32),
        "candidate_year_range_missing": np.zeros(row_count, dtype=np.float32),
        "query_first_token": np.asarray(["al"] * row_count, dtype=object),
        "query_year": np.asarray([2012] * row_count, dtype=np.float32),
        "query_year_missing": np.zeros(row_count, dtype=np.float32),
        "query_has_affiliations": np.ones(row_count, dtype=np.float32),
        "affiliation_overlap": np.asarray([0.8, 0.2, 0.5], dtype=np.float32)[:row_count],
        "coauthor_overlap": np.asarray([0.7, 0.1, 0.4], dtype=np.float32)[:row_count],
        "year_compatibility": np.asarray([1.0, 0.5, 0.8], dtype=np.float32)[:row_count],
        "specter_exemplar_similarity": np.asarray([0.8, 0.2, 0.5], dtype=np.float32)[:row_count],
        "min_distance": np.asarray([0.1, 0.4, 0.2], dtype=np.float32)[:row_count],
        "mean_distance": np.asarray([0.2, 0.45, 0.25], dtype=np.float32)[:row_count],
        "top3_mean_distance": np.asarray([0.15, 0.43, 0.22], dtype=np.float32)[:row_count],
        "top5_mean_distance": np.asarray([0.12, 0.42, 0.21], dtype=np.float32)[:row_count],
        "last_name_count_min_rarity": np.zeros(row_count, dtype=np.float32),
        "candidate_last_name_count_min_rarity": np.zeros(row_count, dtype=np.float32),
        "candidate_last_first_name_count_min_rarity": np.zeros(row_count, dtype=np.float32),
        "last_first_name_count_min_rarity": np.zeros(row_count, dtype=np.float32),
        "first_prefix_x_last_first_name_count_min_rarity": np.zeros(row_count, dtype=np.float32),
        "candidate_cluster_max_paper_author_count": np.asarray([4.0, 6.0, 8.0], dtype=np.float32)[:row_count],
        "paper_author_list_max_jaccard": np.asarray([1.0, 0.5, 0.0], dtype=np.float32)[:row_count],
        "paper_author_list_max_containment": np.asarray([1.0, 0.75, 0.0], dtype=np.float32)[:row_count],
        "paper_author_list_max_overlap_count": np.asarray([3.0, 2.0, 0.0], dtype=np.float32)[:row_count],
        "local_author_window10_jaccard_max": np.asarray([0.5, 0.25, 0.0], dtype=np.float32)[:row_count],
        "local_author_window10_overlap_count_max": np.asarray([3.0, 2.0, 0.0], dtype=np.float32)[:row_count],
        "best_author_count_log_absdiff": np.asarray([0.0, 0.5, 1.0], dtype=np.float32)[:row_count],
    }


def test_promoted_non_pairwise_row_features_use_current_score_order_for_rank_features() -> None:
    candidate_batch = LinkerCandidateBatch(
        row_count=3,
        left_signature_indices=np.asarray([10, 10, 10], dtype=np.uint32),
        right_signature_indices=np.asarray([1, 2, 3], dtype=np.uint32),
        pair_row_indices=np.asarray([0, 1, 2], dtype=np.uint32),
        row_query_signature_indices=np.asarray([10, 10, 10], dtype=np.uint32),
        row_component_keys=("old_rank1", "current_winner", "third"),
    )
    row_signals = _base_row_signals(3)
    row_signals["candidate_component_key"] = np.asarray(["old_rank1", "current_winner", "third"], dtype=object)
    row_signals["retrieval_score"] = np.asarray([0.50, 0.90, 0.20], dtype=np.float32)
    row_signals["retrieval_rank"] = np.asarray([1, 2, 3], dtype=np.float32)
    row_signals["family_id"] = np.asarray(["alice", "bob", "bob"], dtype=object)

    features = build_promoted_non_pairwise_row_features(candidate_batch, row_signals)

    np.testing.assert_allclose(features["retrieval_rank"], [2.0, 1.0, 3.0])
    np.testing.assert_allclose(features["retrieval_reciprocal_rank"], [0.5, 1.0, 1.0 / 3.0], atol=1e-6)
    np.testing.assert_allclose(features["same_family_as_heuristic_choice"], [1.38, 1.48, 0.99], rtol=1e-6)
    np.testing.assert_allclose(features["strong_positive_anchor_score"], [0.09, 0.12, 0.16], rtol=1e-6)
    np.testing.assert_allclose(features["weak_residual_anchor_score"], [0.0, 0.248, 0.224], rtol=1e-6)
    np.testing.assert_allclose(features["sparse_relative_winner_score"], [0.0, 0.248, 0.0], rtol=1e-6)


def _frozen_reference(case: str) -> dict[str, np.ndarray]:
    """Load the retired Python reference's row features for one test case.

    The retired row-wise Python reference computed these values at ad2e4952, where Rust matched it.
    Values are stored as float64; null marks NaN.
    """
    stored = json.loads(FROZEN_ROW_FEATURES.read_text(encoding="utf-8"))[case]
    return {column: np.asarray([np.nan if v is None else v for v in values]) for column, values in stored.items()}


def _assert_matches_frozen_reference(case: str, rust_features: dict[str, np.ndarray]) -> None:
    expected = _frozen_reference(case)
    assert rust_features.keys() == expected.keys()
    for column in rust_features:
        np.testing.assert_allclose(rust_features[column], expected[column], rtol=1e-6, atol=1e-6, err_msg=column)


def _accented_names_case() -> tuple[LinkerCandidateBatch, dict[str, object]]:
    candidate_batch = LinkerCandidateBatch(
        row_count=3,
        left_signature_indices=np.asarray([10, 10, 11], dtype=np.uint32),
        right_signature_indices=np.asarray([1, 2, 3], dtype=np.uint32),
        pair_row_indices=np.asarray([0, 1, 2], dtype=np.uint32),
        row_query_signature_indices=np.asarray([10, 10, 11], dtype=np.uint32),
        row_component_keys=("c0", "c1", "c2"),
    )
    row_signals = _base_row_signals(3)
    row_signals["retrieval_score"] = np.asarray([0.9, 0.8, 0.7], dtype=np.float32)
    row_signals["retrieval_rank"] = np.asarray([1, 2, 1], dtype=np.float32)
    row_signals["family_id"] = np.asarray(["alice", "alice", "alice"], dtype=object)
    row_signals["query_first_token"] = np.asarray(["Él", "El", "Zoë"], dtype=object)
    row_signals["dominant_first_name"] = np.asarray(["Élodie", "Elodie", "Zoe"], dtype=object)
    return candidate_batch, row_signals


def _missing_evidence_case() -> tuple[LinkerCandidateBatch, dict[str, object]]:
    queries = [10, 10, 10, 11, 12, 12]
    candidate_batch = LinkerCandidateBatch(
        row_count=6,
        left_signature_indices=np.asarray(queries, dtype=np.uint32),
        right_signature_indices=np.asarray([1, 2, 3, 4, 5, 6], dtype=np.uint32),
        pair_row_indices=np.arange(6, dtype=np.uint32),
        row_query_signature_indices=np.asarray(queries, dtype=np.uint32),
        row_component_keys=("c0", "c1", "c2", "c3", "c4", "c5"),
    )
    signals = {
        key: np.concatenate([np.asarray(value), np.asarray(value)[:1], np.asarray(value)[:2]])
        for key, value in _base_row_signals(3).items()
    }
    signals["candidate_component_key"] = np.asarray(["c0", "c1", "c2", "c3", "c4", "c5"], dtype=object)
    signals["retrieval_score"] = np.asarray([0.9, 0.8, 0.7, 0.6, 0.9, 0.5], dtype=np.float32)
    signals["retrieval_rank"] = np.asarray([1, 2, 3, 1, 1, 2], dtype=np.float32)
    # Rows 4 and 5 form a group without any scored pair, and their dominant first names differ.
    signals["min_distance"][4:] = np.nan
    signals["top5_mean_distance"][4:] = np.nan
    signals["dominant_first_name"][4:] = np.asarray(["bob", "carol"], dtype=object)
    # Row 1 has no scored pair, no dominant first name, and no affiliation overlap.
    signals["min_distance"][1] = np.nan
    signals["top5_mean_distance"][1] = np.nan
    signals["dominant_first_name"][1] = ""
    signals["affiliation_overlap"][1] = np.nan
    # Row 2 has a query without a year; row 3 a candidate without a year range and a query without affiliations.
    signals["query_year_missing"][2] = 1.0
    signals["candidate_year_range_missing"][3] = 1.0
    signals["query_has_affiliations"][3] = 0.0
    signals["query_first_token"][3] = ""
    return candidate_batch, signals


def test_rust_promoted_non_pairwise_row_features_match_frozen_reference() -> None:
    rust_features = build_promoted_non_pairwise_row_features(*_accented_names_case())

    assert "retrieval_rank_fraction" not in rust_features
    assert "retrieval_score_gap_vs_best_competitor" not in rust_features
    _assert_matches_frozen_reference("accented_names", rust_features)


def test_missing_row_evidence_stays_missing() -> None:
    """LightGBM handles NaN natively, so missing evidence must reach it as NaN, never as a number."""
    candidate_batch, signals = _missing_evidence_case()
    rust = build_promoted_non_pairwise_row_features(candidate_batch, signals)

    _assert_matches_frozen_reference("missing_evidence", rust)
    missing = {
        "min_distance": [1, 4, 5],
        "top5_mean_distance": [1, 4, 5],
        # Row 3 is a lone candidate without a competitor gap.
        "anchor_evidence_count": [1, 3, 4, 5],
        "strong_positive_anchor_score": [1, 4, 5],
        "candidate_dominant_first_name_length": [1],
        "query_first_prefix_match_any_length": [1, 3],
        # Without any distance, group 12 has no best top-5 candidate to match.
        "same_dominant_first_as_best_top5": [1, 4, 5],
        "same_family_as_heuristic_choice": [1, 4, 5],
        # A known different family or a lower rank fixes these at 0.0 without a distance.
        "weak_residual_anchor_score": [3, 4],
        "sparse_relative_winner_score": [3, 4],
        "affiliation_contradiction_severity": [1, 3],
        "year_gap_to_candidate_range": [2, 3],
        "year_gap_signed_to_candidate_range": [2, 3],
        "candidate_year_span": [3],
    }
    for column, rows in missing.items():
        assert np.flatnonzero(np.isnan(rust[column])).tolist() == rows, column
    # Present evidence keeps real zeros: the query year lies inside row 0's candidate range.
    assert rust["year_gap_to_candidate_range"][0] == 0.0
    # The best top-5 candidate ignores the missing distance, so row 0 still matches it.
    assert rust["same_dominant_first_as_best_top5"][0] == 1.0
    assert rust["weak_residual_anchor_score"][[1, 5]].tolist() == [0.0, 0.0]
    assert rust["sparse_relative_winner_score"][[1, 5]].tolist() == [0.0, 0.0]
    # A score, rank, size or year flag is present on every row; NaN there is invalid input.
    signals["retrieval_score"][0] = np.nan
    with pytest.raises(ValueError, match="retrieval_score.*present on every row"):
        build_promoted_non_pairwise_row_features(candidate_batch, signals)


def test_promoted_row_features_reject_missing_rust_feature(monkeypatch: pytest.MonkeyPatch) -> None:
    candidate_batch = LinkerCandidateBatch(
        row_count=1,
        left_signature_indices=np.asarray([10], dtype=np.uint32),
        right_signature_indices=np.asarray([1], dtype=np.uint32),
        pair_row_indices=np.asarray([0], dtype=np.uint32),
        row_query_signature_indices=np.asarray([10], dtype=np.uint32),
        row_component_keys=("c1",),
        retrieval_scores=np.asarray([0.9], dtype=np.float32),
        retrieval_ranks=np.asarray([1], dtype=np.uint16),
    )
    row_signals = _base_row_signals(1)
    row_signals["retrieval_score"] = np.asarray([0.9], dtype=np.float32)
    row_signals["retrieval_rank"] = np.asarray([1.0], dtype=np.float32)
    original = s2and_rust.promoted_linker_non_pairwise_features

    def stale_result(payload, **kwargs):
        result = dict(original(payload, **kwargs))
        del result["min_distance"]
        return result

    monkeypatch.setattr(s2and_rust, "promoted_linker_non_pairwise_features", stale_result)
    with pytest.raises(RuntimeError, match="missing columns.*min_distance"):
        build_promoted_non_pairwise_row_features(candidate_batch, row_signals)


def test_promoted_row_features_reject_incomplete_rust_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    candidate_batch = LinkerCandidateBatch(
        row_count=1,
        left_signature_indices=np.asarray([10], dtype=np.uint32),
        right_signature_indices=np.asarray([1], dtype=np.uint32),
        pair_row_indices=np.asarray([0], dtype=np.uint32),
        row_query_signature_indices=np.asarray([10], dtype=np.uint32),
        row_component_keys=("c1",),
        retrieval_scores=np.asarray([0.9], dtype=np.float32),
        retrieval_ranks=np.asarray([1], dtype=np.uint16),
    )
    row_signals = _base_row_signals(1)
    row_signals["retrieval_score"] = np.asarray([0.9], dtype=np.float32)
    row_signals["retrieval_rank"] = np.asarray([1.0], dtype=np.float32)
    original = s2and_rust.promoted_linker_non_pairwise_features

    def stale_result(payload, **kwargs):
        result = dict(original(payload, **kwargs))
        result["telemetry"] = {"generated_family_id_count": 0}
        return result

    monkeypatch.setattr(s2and_rust, "promoted_linker_non_pairwise_features", stale_result)
    with pytest.raises(RuntimeError, match="telemetry schema mismatch"):
        build_promoted_non_pairwise_row_features(candidate_batch, row_signals)


def test_row_features_report_generated_family_ids_and_signed_year_gaps() -> None:
    candidate_batch = LinkerCandidateBatch(
        row_count=3,
        left_signature_indices=np.asarray([10, 10, 11], dtype=np.uint32),
        right_signature_indices=np.asarray([1, 2, 3], dtype=np.uint32),
        pair_row_indices=np.asarray([0, 1, 2], dtype=np.uint32),
        row_query_signature_indices=np.asarray([10, 10, 11], dtype=np.uint32),
        row_component_keys=("c0", "c1", "c2"),
    )
    row_signals = _base_row_signals(3)
    row_signals["retrieval_score"] = np.asarray([0.9, 0.8, 0.7], dtype=np.float32)
    row_signals["retrieval_rank"] = np.asarray([1, 2, 1], dtype=np.float32)
    row_signals["family_id"] = None
    row_signals["query_year"] = np.asarray([2008.0, 2020.0, 2012.0], dtype=np.float32)

    features, telemetry = build_promoted_non_pairwise_row_features_with_telemetry(candidate_batch, row_signals)

    assert telemetry["generated_family_id_count"] == 3
    assert telemetry["generic_family_override_count"] == 3
    np.testing.assert_allclose(features["candidate_year_span"], [5.0] * 3)
    np.testing.assert_allclose(features["year_gap_to_candidate_range"], [2.0, 5.0, 0.0])
    np.testing.assert_allclose(features["year_gap_signed_to_candidate_range"], [-2.0, 5.0, 0.0])


def test_linker_and_gate_year_features_ignore_corpus_placeholders() -> None:
    rows = LinkerCandidateBatch(
        row_count=3,
        left_signature_indices=np.asarray([10, 11, 12], dtype=np.uint32),
        right_signature_indices=np.asarray([1, 2, 3], dtype=np.uint32),
        pair_row_indices=np.asarray([0, 1, 2], dtype=np.uint32),
        row_query_signature_indices=np.asarray([10, 11, 12], dtype=np.uint32),
        row_component_keys=("c0", "c1", "c2"),
    )
    signals = _base_row_signals(3)
    signals["retrieval_score"] = np.asarray([1.0] * 3, dtype=np.float32)
    signals["retrieval_rank"] = np.asarray([1] * 3, dtype=np.float32)
    signals["query_year"] = np.asarray([1601, 2020, 2020], dtype=np.float32)
    signals["candidate_year_min"] = np.asarray([2010, 1800, 2010], dtype=np.float32)
    features = build_promoted_non_pairwise_row_features(rows, signals)

    signals["candidate_year_min"] = np.asarray([1700] * 3, dtype=np.float32)
    signals["candidate_year_max"] = np.asarray([1800] * 3, dtype=np.float32)
    upper_placeholder = build_promoted_non_pairwise_row_features(rows, signals)
    # Placeholder years are missing years, so the year features are missing too.
    for feature in ("year_compatibility", "candidate_year_span", "year_gap_to_candidate_range"):
        np.testing.assert_array_equal(upper_placeholder[feature], [np.nan] * 3)
    np.testing.assert_allclose(features["year_compatibility"], [np.nan, np.nan, 0.8])
    np.testing.assert_allclose(features["candidate_year_span"], [5.0, np.nan, 5.0])
    for feature in ("year_gap_to_candidate_range", "year_gap_signed_to_candidate_range"):
        np.testing.assert_allclose(features[feature], [np.nan, np.nan, 5.0])
