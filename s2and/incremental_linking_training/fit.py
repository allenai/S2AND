"""Fit the linker ranker and attach its cutoff gate."""

from __future__ import annotations

import logging
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from s2and.incremental_linking.contracts import DEFAULT_RETRIEVAL_TOP_K
from s2and.model_pairwise import _fitted_forest_stats, _validate_native_lightgbm_model

from .gate import _summarize_training_gate_buckets
from .ranker import (
    DEFAULT_CLASSIC_N_JOBS,
    CalibratedClassicModel,
    _apply_classic_train_row_cap,
    _build_classic_classifier,
    _classic_feature_matrix,
    _drop_unlabeled_singleton_orcid_rows,
    _filter_candidate_rows_to_retrieval_top_k,
    _resolve_classic_monotone_constraints,
    validate_linker_fast_plan_budgets,
)


def fit_linker(
    spec: dict[str, Any],
    *,
    fit_pool_rows: pd.DataFrame,
    gate_config: dict[str, Any],
    n_jobs: int = DEFAULT_CLASSIC_N_JOBS,
) -> CalibratedClassicModel:
    """Fit the booster on judged candidates from the frozen fit pool.

    Args:
        spec: Ordered features, LightGBM parameters, and an optional ``random_state`` (default 13).
        fit_pool_rows: Featureized fit-pool candidate windows.
        gate_config: Cutoff gate to package with the ranker.
        n_jobs: Number of classifier workers.

    Returns:
        Booster, cutoff gate, and training diagnostics.
    """
    feature_columns = tuple(spec["feature_columns"])
    retrieval_top_k = int(spec.get("retrieval_top_k", DEFAULT_RETRIEVAL_TOP_K))
    if retrieval_top_k <= 0:
        raise ValueError("classic.retrieval_top_k must be positive")
    monotone_constraints = _resolve_classic_monotone_constraints(spec, feature_columns)
    train_df = fit_pool_rows.loc[fit_pool_rows["candidate_gold_scored"]].reset_index(drop=True)
    train_df, unlabeled_singleton_filter_summary = _drop_unlabeled_singleton_orcid_rows(
        train_df,
        context="classic_train",
    )
    train_rows_before_retrieval_window = int(len(train_df))
    train_df = _filter_candidate_rows_to_retrieval_top_k(
        train_df,
        retrieval_top_k=retrieval_top_k,
        context="classic_train",
    )
    train_rows_after_retrieval_window = int(len(train_df))
    train_df["label"] = pd.to_numeric(train_df["label"], errors="coerce").fillna(0).astype(np.int8)
    if train_df.empty:
        raise ValueError("No judged training rows within the retrieval window")
    train_df, train_filter_summary = _apply_classic_train_row_cap(
        train_df,
        rule_name=spec.get("train_row_cap_rule"),
        min_train_limit=(int(spec["train_row_cap_min_limit"]) if "train_row_cap_min_limit" in spec else None),
    )
    training_gate_bucket_summary = _summarize_training_gate_buckets(train_df)
    train_matrix = _classic_feature_matrix(train_df, feature_columns).to_numpy(dtype=np.float32)
    train_labels = train_df["label"].to_numpy(dtype=np.int8, copy=False)
    group_sizes = train_df["query_group_id"].astype(str).value_counts(sort=False)
    sample_weight = (1.0 / train_df["query_group_id"].astype(str).map(group_sizes).astype(float)).to_numpy(
        dtype=np.float32
    )
    model = _build_classic_classifier(
        spec["best_params"],
        monotone_constraints=monotone_constraints,
        n_jobs=n_jobs,
        random_state=int(spec.get("random_state", 13)),
    )
    started = perf_counter()
    model.fit(train_matrix, train_labels, sample_weight=sample_weight)
    train_seconds = float(perf_counter() - started)
    training_summary = {
        "ranker_refit": True,
        "rows": int(len(train_df)),
        "queries": int(train_df["query_group_id"].astype(str).nunique()),
        "positive_rows": int(train_df["label"].sum()),
        "gate_bucket_query_counts": training_gate_bucket_summary["query_counts"],
        "gate_bucket_row_counts": training_gate_bucket_summary["row_counts"],
        "elapsed_seconds": train_seconds,
        "retrieval_top_k": retrieval_top_k,
        "rows_removed_above_retrieval_top_k": (train_rows_before_retrieval_window - train_rows_after_retrieval_window),
        "unlabeled_singleton_orcid_filter_summary": unlabeled_singleton_filter_summary,
        "train_filter_summary": train_filter_summary,
    }

    _validate_native_lightgbm_model(model, "linker ranker")
    # Record the forest shape so a slow linker shows up in the report; the native scorer still accepts it.
    try:
        training_summary["forest_structure"] = validate_linker_fast_plan_budgets(model)
        training_summary["fast_plan_budgets_ok"] = True
    except ValueError as exc:
        logging.getLogger("s2and").warning("Linker booster exceeded native BatchPlan speed budget: %s", exc)
        stats = _fitted_forest_stats(model)
        keys = ("num_trees", "total_leaves", "max_leaves", "distinct_thresholds", "max_thresholds_per_feature")
        training_summary["forest_structure"] = dict(zip(keys, stats, strict=True))
        training_summary["fast_plan_budgets_ok"] = False
    return CalibratedClassicModel(
        model=model,
        gate_config=gate_config,
        retrieval_top_k=retrieval_top_k,
        training_summary=training_summary,
        abstain_rule_summary={"logistic_gate_config": gate_config},
    )
