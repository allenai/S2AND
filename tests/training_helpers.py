"""Deterministic training inputs for frozen linker tests."""

from typing import Any

import pandas as pd


def _classic_candidate_rows(
    query_specs: list[tuple[str, str, str, bool]],
) -> pd.DataFrame:
    """Create labeled candidates both inside and outside the retrieval cutoff."""
    rows: list[dict[str, Any]] = []
    for query_index, (query_id, base_group_id, dataset, has_positive) in enumerate(query_specs):
        for rank in (1, 2, 30):
            label = int((has_positive and rank == 1) or (not has_positive and rank == 30))
            rows.append(
                {
                    "query_group_id": query_id,
                    "base_group_id": base_group_id,
                    "dataset": dataset,
                    "query_view": "full",
                    "query_first_token": "alex",
                    "candidate_component_key": f"{query_id}:candidate:{rank}",
                    "retrieval_rank": rank,
                    "label": label,
                    "tiny_score": float(label * 2 + query_index / 10 - rank / 100),
                }
            )
    return pd.DataFrame(rows)


def tiny_fit_pool() -> tuple[dict[str, Any], pd.DataFrame]:
    """Return featureized rows with one unjudged query and one row above top-2 per query."""
    rows = _classic_candidate_rows([(f"train-{i}", f"train-base-{i}", "train", i % 2 == 0) for i in range(13)])
    rows["candidate_gold_scored"] = rows["query_group_id"] != "train-12"
    return {
        "feature_columns": ["tiny_score"],
        "retrieval_top_k": 2,
        "best_params": {
            "learning_rate": 0.1,
            "max_depth": 2,
            "min_child_samples": 1,
            "n_estimators": 5,
            "num_leaves": 4,
        },
    }, rows
