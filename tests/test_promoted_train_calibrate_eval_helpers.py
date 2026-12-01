"""Regression tests for promoted train/calibrate/eval helper functions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from s2and.incremental_linking.logistic_gate import (
    LOGISTIC_GATE_ERROR_WEIGHTS,
    load_logistic_gate_config,
    logistic_gate_config,
)
from s2and.incremental_linking_training.evaluate import (
    _evaluate_logistic_manual_holdout,
    _evaluate_logistic_scored_windows,
)
from s2and.incremental_linking_training.gate import _summarize_training_gate_buckets
from s2and.incremental_linking_training.ranker import (
    _apply_classic_train_row_cap,
    _build_classic_classifier,
    _classic_feature_matrix,
    _drop_unlabeled_singleton_orcid_rows,
    _filter_candidate_rows_to_retrieval_top_k,
    _resolve_classic_monotone_constraints,
)


def test_drop_unlabeled_singleton_orcid_rows_reports_removed_queries() -> None:
    rows = pd.DataFrame(
        {
            "query_group_id": ["drop_me", "keep_me", "mixed", "mixed"],
            "label": [0, 1, 0, 1],
            "supervision_type": [
                "unlabeled_singleton_orcid",
                "positive_repeat_orcid",
                "unlabeled_singleton_orcid",
                "positive_repeat_orcid",
            ],
        }
    )

    cleaned, summary = _drop_unlabeled_singleton_orcid_rows(rows, context="unit")

    assert cleaned["query_group_id"].tolist() == ["keep_me", "mixed"]
    assert summary["rows_removed"] == 2
    assert summary["negative_rows_removed"] == 2
    assert summary["queries_removed"] == 1


def test_filter_candidate_rows_to_retrieval_top_k_rejects_invalid_ranks() -> None:
    rows = pd.DataFrame({"retrieval_rank": [1, 0, 1.5, "bad"]})

    with pytest.raises(ValueError, match="retrieval_rank must contain positive integers"):
        _filter_candidate_rows_to_retrieval_top_k(
            rows,
            retrieval_top_k=1,
            context="unit",
        )


def test_apply_classic_train_row_cap_preserves_positive_queries() -> None:
    train_df = pd.DataFrame(
        {
            "query_group_id": [1, 1, 1, 1, "q2", "q2", "q2", 3, 3, 3],
            "retrieval_rank": [1, 2, 6, 8, 1, 3, 7, 1, 5, 7],
            "label": [0, 0, 1, 0, 0, 1, 0, 0, 0, 0],
        }
    )
    selected, summary = _apply_classic_train_row_cap(
        train_df,
        rule_name="max_of_min_limit_and_first_positive_rank",
        min_train_limit=5,
    )
    assert selected.groupby("query_group_id", sort=False)["retrieval_rank"].max().to_dict() == {
        1: 6,
        "q2": 3,
        3: 5,
    }
    assert summary is not None
    assert summary["lost_positive_queries"] == 0
    assert summary["positive_rows_after"] == 2
    assert summary["queries_with_row_cap_above_min"] == 1


def test_logistic_eval_summarizes_fresh_and_empty_holdouts() -> None:
    manual_holdout = pd.DataFrame(
        {
            "query_case_id": ["q1", "q1", "q2", "q2"],
            "dataset": ["demo", "demo", "demo", "demo"],
            "query_view": ["full", "full", "full", "full"],
            "review_bucket": ["rescue", "rescue", "easy", "easy"],
            "candidate_component_key": ["wrong", "right", "negative", "distractor"],
            "retrieval_rank": [1, 2, 1, 2],
            "binary_safe_link_target": [0, 1, 0, 0],
        }
    )
    gate_config = logistic_gate_config(
        feature_names=("chosen_probability",),
        weights=np.asarray([[-10.0, 0.0, 10.0]], dtype=np.float64),
        bias=np.asarray([5.0, 0.0, -5.0], dtype=np.float64),
        missing_values=np.asarray([0.0], dtype=np.float64),
        calibration_mode="unit_test_manual_holdout",
        error_weights=LOGISTIC_GATE_ERROR_WEIGHTS,
    )

    gate = load_logistic_gate_config(gate_config)
    summary = _evaluate_logistic_manual_holdout(
        manual_holdout,
        probabilities=np.array([0.1, 0.9, 0.1, 0.05], dtype=np.float64),
        gate=gate,
    )

    assert summary["overall"]["balanced_accuracy"] == 1.0
    assert summary["by_bucket"]["rescue"]["positive_recall"] == 1.0
    assert summary["by_bucket"]["easy"]["negative_recall"] == 1.0

    candidate_rows = pd.DataFrame(
        columns=["query_group_id", "dataset", "query_view", "candidate_component_key", "retrieval_rank", "label"]
    )
    window_summary = _evaluate_logistic_scored_windows(
        candidate_rows,
        probabilities=np.asarray([], dtype=np.float64),
        gate=gate,
    )

    assert window_summary["5"]["overall"]["n_queries"] == 0
    assert window_summary["25"]["overall"]["n_queries"] == 0

    manual_summary = _evaluate_logistic_manual_holdout(
        manual_holdout.iloc[:0],
        probabilities=np.asarray([], dtype=np.float64),
        gate=gate,
    )

    assert manual_summary["overall"]["n_queries"] == 0
    assert manual_summary["by_bucket"] == {}


def test_classic_feature_matrix_preserves_valid_cells_and_rejects_invalid_inputs() -> None:
    """Stored values stay authoritative and missing cells remain NaN for LightGBM."""

    df = pd.DataFrame([{"title_overlap": None, "cluster_size": 17, "cluster_size_log": 99.0}])
    features = _classic_feature_matrix(df, ("title_overlap", "cluster_size", "cluster_size_log"))

    assert np.isnan(features.iloc[0]["title_overlap"])
    assert features.iloc[0]["cluster_size"] == 17.0
    assert features.iloc[0]["cluster_size_log"] == 99.0

    cases = (
        ({"cluster_size": 17}, ("cluster_size", "cluster_size_log"), "missing_features"),
        ({"title_overlap": 0.25}, ("title_overlap", "cluster_size"), "missing required feature inputs"),
        ({"title_overlap": "not-a-number", "cluster_size": 17}, ("title_overlap", "cluster_size"), "non-numeric"),
        ({"title_overlap": np.inf, "cluster_size": 17}, ("title_overlap", "cluster_size"), "infinite"),
    )
    for row, features, message in cases:
        with pytest.raises(ValueError, match=message):
            _classic_feature_matrix(pd.DataFrame([row]), features)


def test_resolve_classic_monotone_constraints_requires_explicit_opt_in() -> None:
    feature_columns = ("title_overlap", "cluster_size", "min_distance")
    assert _resolve_classic_monotone_constraints({}, feature_columns) is None
    assert _resolve_classic_monotone_constraints(
        {"monotone_constraints": [1, 0, 0]},
        feature_columns,
    ) == [1, 0, 0]


def test_summarize_training_gate_buckets_counts_queries_and_rows() -> None:
    """Training bucket counts should reflect the post-filter query windows."""

    train_df = pd.DataFrame(
        {
            "query_group_id": ["multi_multi", "multi_multi", "single_single"],
            "query_first_token": ["anna", "anna", "a"],
            "query_view": ["full", "full", "initial_only"],
            "candidate_component_key": ["c1", "c2", "c3"],
        }
    )

    summary = _summarize_training_gate_buckets(train_df)

    assert summary["query_counts"]["multi_candidate|multi_letter_first"] == 1
    assert summary["row_counts"]["multi_candidate|multi_letter_first"] == 2
    assert summary["query_counts"]["single_candidate|single_letter_first"] == 1
    assert summary["row_counts"]["single_candidate|single_letter_first"] == 1


def test_build_classic_classifier_uses_configured_thread_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("s2and.thread_config.os.cpu_count", lambda: 8)

    classifier = _build_classic_classifier({}, n_jobs=-1)

    assert classifier.get_params()["n_jobs"] == 8
