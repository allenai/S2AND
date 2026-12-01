"""Evaluate scored candidate windows with the cutoff gate."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from s2and.incremental_linking.logistic_gate import NumpyLogisticGate

from .gate import _apply_promoted_logistic_gate_to_candidate_rows, _rank_candidate_frame, _summarize_predictions
from .ranker import _score_query_choices


def _evaluate_logistic_scored_windows(
    candidate_rows: pd.DataFrame,
    probabilities: np.ndarray,
    gate: NumpyLogisticGate,
    *,
    limits: tuple[int, ...] = (5, 25),
) -> dict[str, dict[str, Any]]:
    """Score and summarize retrieval windows with the fitted logistic gate."""

    results: dict[str, dict[str, Any]] = {}
    if len(probabilities) != len(candidate_rows):
        raise ValueError(f"probabilities length must match rows: {len(probabilities)} != {len(candidate_rows)}")
    for limit in sorted(set(int(limit) for limit in limits)):
        mask = (candidate_rows["retrieval_rank"] <= limit).to_numpy(dtype=bool)
        limited = candidate_rows.loc[mask].copy()
        limited_probabilities = probabilities[np.flatnonzero(mask)]
        predictions = _score_gated_candidate_rows(limited, limited_probabilities, gate)
        results[str(limit)] = {"overall": _summarize_predictions(predictions)}
    return results


def _score_gated_candidate_rows(
    rows: pd.DataFrame, probabilities: np.ndarray, gate: NumpyLogisticGate, *, bucket_column: str | None = None
) -> pd.DataFrame:
    """Rank once and use the same winner for reporting and gate scoring."""
    query_rows = _rank_candidate_frame(
        rows, probabilities, choice_id_column="query_case_id" if bucket_column is not None else None
    )
    choices = _score_query_choices(
        rows,
        probabilities,
        query_id_column="query_group_id",
        include_margin=True,
        bucket_column=bucket_column,
        query_rows=query_rows,
    )
    return _apply_promoted_logistic_gate_to_candidate_rows(rows, choices, probabilities, gate, query_rows=query_rows)


def _evaluate_logistic_manual_holdout(
    manual_holdout: pd.DataFrame,
    probabilities: np.ndarray,
    gate: NumpyLogisticGate,
) -> dict[str, Any]:
    """Score and summarize manual holdout candidates with the logistic gate."""

    candidate_rows = manual_holdout.rename(columns={"binary_safe_link_target": "label"}).copy()
    if "query_group_id" not in candidate_rows and "query_case_id" in candidate_rows:
        candidate_rows["query_group_id"] = candidate_rows["query_case_id"].astype(str)
    predictions = _score_gated_candidate_rows(candidate_rows, probabilities, gate, bucket_column="review_bucket")
    return {
        "overall": _summarize_predictions(predictions),
        "by_bucket": {
            str(bucket): _summarize_predictions(group.copy())
            for bucket, group in predictions.groupby("review_bucket", sort=False)
        },
    }
