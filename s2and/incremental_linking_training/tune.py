"""Guarded hyperparameter optimization for the incremental linker ranker.

Search runs over balanced surname-family cross-validation folds on frozen
``fit_pool`` candidate windows using production-exact ranking, serving disallow
vetoes, and strict ``p > t`` cutoffs. Replacement of the incumbent requires passing
a paired surname-family and fit-seed repeated-CV gate on a second, distinct family
partition over the same ``fit_pool`` families (with Bonferroni adjustment on the
Top-1 lower bound for selecting among ``confirm_top_k`` finalists; this adjusts for
best-of-K confirmation on Partition B, not the Partition-A search — independent
validation comes from ``gate_thresh`` judging and fresh blocks), plus native
FastPlan/BatchPlan budget and prefix-refit parity checks.

Tuning never finalizes a production bundle: it emits only a candidate target
JSON marked ``candidate_requires_cutoff_recalibration``, an out-of-fold report,
and explicitly provisional link-rate-matched cutoffs.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import Booster
from sklearn.metrics import adjusted_rand_score

from s2and.consts import MAX_FAST_PLAN_LEAVES
from s2and.incremental_linking.contracts import DEFAULT_RETRIEVAL_TOP_K
from s2and.incremental_linking.logistic_gate import LinkerDecisionStatus, rank_linker_candidates
from s2and.model_pairwise import (
    MAX_BATCH_PLAN_TOTAL_THRESHOLDS,
    MAX_FAST_PLAN_THRESHOLDS_PER_FEATURE,
    _fitted_forest_stats,
    intify,
)

from .ranker import (
    DEFAULT_CLASSIC_N_JOBS,
    _build_classic_classifier,
    _classic_feature_matrix,
    _drop_unlabeled_singleton_orcid_rows,
    _filter_candidate_rows_to_retrieval_top_k,
    canonical_linker_params_digest,
    resolved_classic_classifier_params,
    validate_linker_fast_plan_budgets,
)

LINKER_VIEWS = ("full_name", "initial_only")
DEFAULT_LINKER_CONFIRM_SEEDS = (13, 101, 202, 303, 404)
DEFAULT_LINKER_MAX_TREES = 600
DEFAULT_LINKER_PREFIX_CHECKPOINTS = (30, 60, 90, 120, 150, 180, 240, 300, 360, 450, 600)
DEFAULT_LINKER_ARCHIVED_CUTOFFS = (0.868, 0.7917180453332181)
DEFAULT_LINKER_OFFSETS_PP = (-2, 0, 2)
DEFAULT_LINKER_BOOTSTRAP_DRAWS = 10_000
DEFAULT_LINKER_BOOTSTRAP_SEED = 20261201
CANDIDATE_RECALIBRATION_STATUS = "candidate_requires_cutoff_recalibration"
MIN_BATCH_PLAN_TREES = 16
MIN_BATCH_PLAN_LEAVES = 8
DEFAULT_MIN_CONFIRM_SEEDS = 3
CONSTRAINT_DISALLOW_VETOED_COLUMN = "constraint_disallow_vetoed"


def default_linker_search_space(*, max_leaves: int = 128) -> dict[str, Any]:
    """Return the separately-scaled Hyperopt search space for the incremental linker."""
    from hyperopt import hp
    from hyperopt.pyll import scope

    if isinstance(max_leaves, bool) or not isinstance(max_leaves, int) or not 8 <= max_leaves <= MAX_FAST_PLAN_LEAVES:
        raise ValueError(f"max_leaves must be an int in [8, {MAX_FAST_PLAN_LEAVES}], got {max_leaves!r}")
    return {
        "learning_rate": hp.loguniform("learning_rate", float(np.log(0.015)), float(np.log(0.15))),
        "num_leaves": scope.int(hp.qloguniform("num_leaves", float(np.log(8)), float(np.log(max_leaves)), 1)),
        "colsample_bytree": hp.uniform("colsample_bytree", 0.30, 1.0),
        "subsample": hp.uniform("subsample", 0.45, 1.0),
        "min_child_samples": scope.int(hp.qloguniform("min_child_samples", float(np.log(50)), float(np.log(1500)), 1)),
        "min_child_weight": hp.loguniform("min_child_weight", float(np.log(0.001)), float(np.log(10.0))),
        "min_split_gain": hp.loguniform("min_split_gain", float(np.log(0.001)), float(np.log(1.0))),
        "reg_alpha": hp.loguniform("reg_alpha", float(np.log(1e-4)), float(np.log(5.0))),
        "reg_lambda": hp.loguniform("reg_lambda", float(np.log(0.01)), float(np.log(100.0))),
    }


def resolve_prefix_checkpoints(max_trees: int, checkpoints: Sequence[int] | None = None) -> tuple[int, ...]:
    """Return sorted positive boosting-round checkpoints capped at ``max_trees``."""
    if isinstance(max_trees, bool) or not isinstance(max_trees, int) or max_trees <= 0:
        raise ValueError(f"max_trees must be a positive int, got {max_trees!r}")
    raw = DEFAULT_LINKER_PREFIX_CHECKPOINTS if checkpoints is None else checkpoints
    filtered = sorted({int(step) for step in raw if 0 < int(step) <= max_trees})
    if not filtered or filtered[-1] != max_trees:
        filtered.append(max_trees)
    return tuple(filtered)


def _surname_family(block_name: str) -> str:
    text = str(block_name).strip()
    if " " in text:
        return text.split(" ", 1)[1].strip() or text
    return text


def _family_pair_jaccard(left: np.ndarray, right: np.ndarray) -> float:
    same_left = left[:, None] == left[None, :]
    same_right = right[:, None] == right[None, :]
    upper = np.triu(np.ones_like(same_left, dtype=bool), k=1)
    l_pairs = same_left & upper
    r_pairs = same_right & upper
    union = int((l_pairs | r_pairs).sum())
    if union == 0:
        return 0.0
    return float((l_pairs & r_pairs).sum() / union)


def partition_distinctness(left: Sequence[int] | np.ndarray, right: Sequence[int] | np.ndarray) -> dict[str, float]:
    """Measure overlap between two surname-family fold assignments."""
    a = np.asarray(left, dtype=np.int64)
    b = np.asarray(right, dtype=np.int64)
    return {
        "adjusted_rand_index": float(adjusted_rand_score(a, b)),
        "family_pair_jaccard": _family_pair_jaccard(a, b),
    }


def assign_balanced_family_folds(
    family_counts: np.ndarray,
    *,
    n_folds: int = 5,
    seed: int = 42,
    previous: Sequence[int] | None = None,
    restarts: int = 128,
) -> tuple[list[int], float]:
    """Assign surname families to balanced folds without splitting any family.

    ``family_counts`` has shape ``(n_families, n_metrics)`` where columns are
    typically ``(total_queries, initial_only_queries, whole_author_holdout_queries)``.
    When ``previous`` is supplied, prefer assignments with low overlap against it.
    """
    counts = np.asarray(family_counts, dtype=np.float64)
    if counts.ndim != 2 or counts.shape[0] < n_folds:
        raise ValueError(f"Need at least {n_folds} surname families for {n_folds}-fold CV, got {counts.shape[0]}")
    n_families = counts.shape[0]
    totals = counts.sum(axis=0)
    targets = totals / float(n_folds)
    scales = np.where(targets > 0.0, targets, 1.0)
    prev_arr = None if previous is None else np.asarray(previous, dtype=np.int64)

    rng = np.random.default_rng(seed)
    best_assignment: np.ndarray | None = None
    best_score = math.inf
    best_balance = math.inf

    for _ in range(max(1, restarts)):
        # Sort larger families earlier with slight jitter so greedy placement stays balanced.
        weights = counts[:, 0] / max(float(counts[:, 0].max()), 1.0) + 0.15 * rng.random(n_families)
        order = np.argsort(-weights, kind="stable")
        fold_sums = np.zeros((n_folds, counts.shape[1]), dtype=np.float64)
        fold_sizes = np.zeros(n_folds, dtype=np.int64)
        assignment = np.empty(n_families, dtype=np.int64)
        for fam in order:
            row = counts[fam]
            # Place into the fold minimizing the marginal change in total squared normalized imbalance.
            current_err = ((fold_sums - targets[None, :]) / scales[None, :]) ** 2
            candidate_err = ((fold_sums + row[None, :] - targets[None, :]) / scales[None, :]) ** 2
            delta_err = (candidate_err - current_err).sum(axis=1)
            # Give empty folds priority until every fold has at least one family.
            empty_bonus = np.where(fold_sizes == 0, -1e6, 0.0)
            penalties = delta_err + empty_bonus + 1e-6 * fold_sizes
            chosen = int(np.argmin(penalties))
            assignment[fam] = chosen
            fold_sums[chosen] += row
            fold_sizes[chosen] += 1
        balance_loss = float(np.mean(((fold_sums - targets[None, :]) / scales[None, :]) ** 2))
        overlap_penalty = 0.0
        if prev_arr is not None:
            overlap = partition_distinctness(assignment, prev_arr)
            overlap_penalty = 2.0 * max(0.0, overlap["adjusted_rand_index"]) + overlap["family_pair_jaccard"]
        score = balance_loss + overlap_penalty
        if score < best_score:
            best_score = score
            best_balance = balance_loss
            best_assignment = assignment.copy()

    assert best_assignment is not None
    return best_assignment.tolist(), best_balance


def match_strict_cutoff(probabilities: np.ndarray, target_links: float) -> tuple[float, int]:
    """Choose a strict ``p > threshold`` cutoff matching ``target_links`` as closely as possible.

    Prefers fewer links when two attainable counts are equidistant from ``target_links``.
    """
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.size == 0:
        return 1.0, 0
    positive = np.sort(probs[probs > 0.0])[::-1]
    if positive.size == 0:
        return 0.0, 0
    # Enumerate every exact attainable strict-greater count across ties.
    tie_ends = np.flatnonzero(positive[:-1] != positive[1:]) + 1
    counts = np.r_[0, tie_ends, positive.size]
    attainable = [int(count) for count in counts]
    chosen_count = min(attainable, key=lambda count: (abs(count - target_links), count))
    if chosen_count == 0:
        return float(positive[0]), 0
    if chosen_count == positive.size:
        return 0.0, int(positive.size)
    # Every score in positive[:chosen_count] is strictly greater than positive[chosen_count].
    threshold = float(positive[chosen_count])
    actual = int(np.count_nonzero(probs > threshold))
    assert actual == chosen_count, (actual, chosen_count, threshold)
    return threshold, actual


@dataclass(frozen=True)
class LinkerFitPool:
    """Prepared fit-pool candidate windows and query-level supervision arrays."""

    matrix: np.ndarray
    query_group_ids: np.ndarray
    query_index_per_row: np.ndarray
    retrieval_ranks: np.ndarray
    component_keys: tuple[str, ...]
    labels: np.ndarray
    gold_scored: np.ndarray
    sample_weight: np.ndarray
    query_blocks: np.ndarray
    query_initial_only: np.ndarray
    query_wah: np.ndarray
    query_safe: np.ndarray
    query_has_retrieved_positive: np.ndarray
    family_ids_per_query: np.ndarray
    families: tuple[str, ...]
    family_balance: np.ndarray
    feature_columns: tuple[str, ...]
    vetoed: np.ndarray | None = None

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        feature_columns: Sequence[str],
        *,
        retrieval_top_k: int = DEFAULT_RETRIEVAL_TOP_K,
    ) -> LinkerFitPool:
        required = {
            "query_group_id",
            "retrieval_rank",
            "candidate_component_key",
            "label",
            "candidate_gold_scored",
            "dataset",
            "query_view",
            "whole_author_holdout",
            "gold_safe_target",
        }
        if missing := sorted(required - set(df.columns)):
            raise ValueError(f"fit_pool dataframe missing required columns for tuning: {missing}")
        df, _ = _drop_unlabeled_singleton_orcid_rows(df, context="linker_tune")
        features = tuple(str(col) for col in feature_columns)
        frame = _filter_candidate_rows_to_retrieval_top_k(df, retrieval_top_k=retrieval_top_k, context="linker_tune")
        if frame.empty:
            raise ValueError("fit_pool dataframe has no rows inside retrieval_top_k")

        matrix = np.ascontiguousarray(_classic_feature_matrix(frame, features).to_numpy(dtype=np.float32))
        query_codes, unique_queries = pd.factorize(frame["query_group_id"].astype(str), sort=False)
        n_queries = len(unique_queries)
        labels = pd.to_numeric(frame["label"], errors="coerce").fillna(0).astype(np.int8).to_numpy()
        gold_scored = frame["candidate_gold_scored"].astype(bool).to_numpy()
        if ((labels == 1) & ~gold_scored).any():
            raise ValueError("Found positive candidate row with candidate_gold_scored=False")

        scored_per_query = np.bincount(query_codes[gold_scored], minlength=n_queries)
        sample_weight = np.zeros(len(frame), dtype=np.float32)
        sample_weight[gold_scored] = (1.0 / scored_per_query[query_codes[gold_scored]]).astype(np.float32)

        # First row index per query defines query-level metadata; assert consistency across rows.
        first_row = np.zeros(n_queries, dtype=np.int64)
        seen = np.zeros(n_queries, dtype=bool)
        for idx, qid in enumerate(query_codes):
            if not seen[qid]:
                first_row[qid] = idx
                seen[qid] = True

        blocks = frame["dataset"].astype(str).to_numpy()[first_row]
        views = frame["query_view"].astype(str).to_numpy()[first_row]
        if bad_views := set(views) - {"full", "full_name", "initial_only"}:
            raise ValueError(f"Unexpected query_view values in fit_pool: {sorted(bad_views)}")
        initial_only = views == "initial_only"
        wah = frame["whole_author_holdout"].astype(bool).to_numpy()[first_row]
        safe = frame["gold_safe_target"].astype(bool).to_numpy()[first_row]

        vetoed: np.ndarray | None = None
        if CONSTRAINT_DISALLOW_VETOED_COLUMN in frame.columns:
            vetoed = frame[CONSTRAINT_DISALLOW_VETOED_COLUMN].astype(bool).to_numpy()
        eligible_positive = (labels == 1) & ~vetoed if vetoed is not None else labels == 1
        has_pos = np.zeros(n_queries, dtype=bool)
        np.logical_or.at(has_pos, query_codes, eligible_positive)

        family_per_query = np.array([_surname_family(block) for block in blocks], dtype=object)
        family_codes, unique_families = pd.factorize(family_per_query, sort=True)
        balance = np.column_stack(
            [
                np.bincount(family_codes, minlength=len(unique_families)),
                np.bincount(family_codes[initial_only], minlength=len(unique_families)),
                np.bincount(family_codes[wah], minlength=len(unique_families)),
            ]
        )
        return cls(
            matrix=matrix,
            query_group_ids=frame["query_group_id"].astype(str).to_numpy(),
            query_index_per_row=query_codes.astype(np.int64),
            retrieval_ranks=pd.to_numeric(frame["retrieval_rank"]).astype(np.int64).to_numpy(),
            component_keys=tuple(frame["candidate_component_key"].astype(str).tolist()),
            labels=labels,
            gold_scored=gold_scored,
            sample_weight=sample_weight,
            query_blocks=blocks,
            query_initial_only=initial_only,
            query_wah=wah,
            query_safe=safe,
            query_has_retrieved_positive=has_pos,
            family_ids_per_query=family_codes.astype(np.int64),
            families=tuple(str(fam) for fam in unique_families),
            family_balance=balance,
            feature_columns=features,
            vetoed=vetoed,
        )

    @property
    def n_queries(self) -> int:
        return int(len(self.query_blocks))

    @property
    def n_families(self) -> int:
        return int(len(self.families))

    def fold_masks(self, family_assignment: Sequence[int], fold: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(train_row_indices, held_row_indices)`` for ``fold``."""
        assigned_per_query = np.asarray(family_assignment, dtype=np.int64)[self.family_ids_per_query]
        held_query = assigned_per_query == fold
        held_row_mask = held_query[self.query_index_per_row]
        train_rows = np.flatnonzero(~held_row_mask & self.gold_scored)
        held_rows = np.flatnonzero(held_row_mask)
        return train_rows, held_rows


def evaluate_oof_linker_predictions(
    pool: LinkerFitPool,
    oof_probabilities: np.ndarray,
    *,
    archived_cutoffs: tuple[float, float] = DEFAULT_LINKER_ARCHIVED_CUTOFFS,
    target_link_counts: Mapping[str, int] | None = None,
    offsets_pp: Sequence[int] = DEFAULT_LINKER_OFFSETS_PP,
) -> dict[str, Any]:
    """Score full-window OOF predictions using production ranking and strict ``p > t`` cutoffs."""
    probs = np.asarray(oof_probabilities, dtype=np.float64)
    if probs.shape != (len(pool.labels),):
        raise ValueError(f"oof_probabilities shape {probs.shape} != ({len(pool.labels)},)")

    ranked = rank_linker_candidates(
        pool.query_group_ids,
        probs,
        retrieval_ranks=pool.retrieval_ranks,
        component_keys=pool.component_keys,
        vetoed=pool.vetoed,
    )
    best_rows = np.asarray(ranked.best_rows, dtype=np.int64)
    best_qids = pool.query_index_per_row[best_rows]
    # Align best_rows and statuses into canonical query index order 0..n_queries-1.
    aligned_best = np.empty(pool.n_queries, dtype=np.int64)
    aligned_best[best_qids] = best_rows
    aligned_status = np.empty(pool.n_queries, dtype=np.int64)
    aligned_status[best_qids] = ranked.statuses
    gate_eligible = aligned_status == int(LinkerDecisionStatus.GATE)

    chosen_prob = probs[aligned_best]
    chosen_label = pool.labels[aligned_best]
    chosen_scored = pool.gold_scored[aligned_best]

    # Weighted binary log loss over gold-scored candidate rows.
    scored_mask = pool.gold_scored
    clipped = np.clip(probs[scored_mask], 1e-15, 1.0 - 1e-15)
    y_s = pool.labels[scored_mask].astype(np.float64)
    w_s = pool.sample_weight[scored_mask].astype(np.float64)
    weighted_logloss = float(np.sum(w_s * -(y_s * np.log(clipped) + (1.0 - y_s) * np.log(1.0 - clipped))) / np.sum(w_s))

    hit = chosen_label == 1
    retrieved = pool.query_has_retrieved_positive
    retrieved_count = int(retrieved.sum())
    top1_hits = int((hit & retrieved).sum())
    top1_rate = float(top1_hits / retrieved_count) if retrieved_count else 0.0
    family_top1_hits = np.bincount(pool.family_ids_per_query[hit & retrieved], minlength=pool.n_families).tolist()

    view_masks = {
        "full_name": ~pool.query_initial_only,
        "initial_only": pool.query_initial_only,
    }
    archived_by_view = {"full_name": float(archived_cutoffs[0]), "initial_only": float(archived_cutoffs[1])}
    archived_counts: dict[str, int] = {}
    for view, mask in view_masks.items():
        archived_counts[view] = int(
            np.count_nonzero(gate_eligible[mask] & (chosen_prob[mask] > archived_by_view[view]))
        )

    ref_counts = (
        dict(archived_counts) if target_link_counts is None else {k: int(v) for k, v in target_link_counts.items()}
    )

    def _scope_metrics(mask: np.ndarray, linked: np.ndarray) -> dict[str, Any]:
        q_count = int(mask.sum())
        safe_m = mask & pool.query_safe
        no_safe_m = mask & ~pool.query_safe
        wah_m = mask & pool.query_wah
        false_abstain = safe_m & ~linked
        no_safe_links = no_safe_m & linked
        wah_links = wah_m & linked
        wrong_cand = safe_m & linked & chosen_scored & (chosen_label == 0)
        unscored_safe = safe_m & linked & ~chosen_scored
        cost_num_per_q = (
            0.25 * false_abstain.astype(np.float64)
            + 1.0 * no_safe_links.astype(np.float64)
            + 1.5 * wrong_cand.astype(np.float64)
        )
        cost_val = float(cost_num_per_q.sum() / q_count) if q_count else 0.0
        fam = pool.family_ids_per_query
        return {
            "queries": q_count,
            "links": int((mask & linked).sum()),
            "whole_author_holdout_false_links": int(wah_links.sum()),
            "no_safe_target_false_links": int(no_safe_links.sum()),
            "wrong_candidate_links": int(wrong_cand.sum()),
            "unscored_safe_links": int(unscored_safe.sum()),
            "false_abstain": int(false_abstain.sum()),
            "conservative_cost": cost_val,
            "family_wah": np.bincount(fam[wah_links], minlength=pool.n_families).tolist(),
            "family_no_safe": np.bincount(fam[no_safe_links], minlength=pool.n_families).tolist(),
            "family_wrong_cand": np.bincount(fam[wrong_cand], minlength=pool.n_families).tolist(),
            "family_unscored_safe": np.bincount(fam[unscored_safe], minlength=pool.n_families).tolist(),
            "family_cost_num": np.bincount(fam, weights=cost_num_per_q, minlength=pool.n_families).tolist(),
            "family_queries": np.bincount(fam[mask], minlength=pool.n_families).tolist(),
        }

    operating_points: dict[str, dict[str, Any]] = {}
    for offset in offsets_pp:
        linked_all = np.zeros(pool.n_queries, dtype=bool)
        per_view_out: dict[str, Any] = {}
        for view, mask in view_masks.items():
            v_queries = int(mask.sum())
            eligible_mask = mask & gate_eligible
            eligible_count = int(eligible_mask.sum())
            target = max(0.0, min(float(eligible_count), ref_counts[view] + float(offset) * v_queries / 100.0))
            threshold, matched_links = match_strict_cutoff(chosen_prob[eligible_mask], target)
            view_linked = gate_eligible & (chosen_prob > threshold)
            linked_all[mask] = view_linked[mask]
            scope = _scope_metrics(mask, linked_all)
            scope.update(
                threshold=threshold,
                target_links=target,
                exact_count_match=(matched_links == int(round(target))) if offset == 0 else None,
            )
            per_view_out[view] = scope
        per_view_out["overall"] = _scope_metrics(np.ones(pool.n_queries, dtype=bool), linked_all)
        operating_points[str(offset)] = per_view_out

    return {
        "verified_top1_rate": top1_rate,
        "verified_top1_hits": top1_hits,
        "retrieved_positive_queries": retrieved_count,
        "family_top1_hits": family_top1_hits,
        "weighted_logloss": weighted_logloss,
        "archived_links": archived_counts,
        "operating_points": operating_points,
    }


def linker_search_objective(candidate: Mapping[str, Any], incumbent: Mapping[str, Any]) -> tuple[float, bool]:
    """Compute scalar search loss (minimize) and search-time feasibility flag.

    Combines Top-1 error with matched-rate conservative cost at ``0 pp`` plus soft
    penalties for excess whole-author-holdout or no-safe-target false links.
    """
    top1_err = 1.0 - float(candidate["verified_top1_rate"])
    cost0 = float(candidate["operating_points"]["0"]["overall"]["conservative_cost"])
    base_loss = 0.5 * top1_err + 0.5 * cost0

    penalty = 0.0
    feasible = True
    for offset_key in ("-2", "0"):
        if offset_key not in candidate["operating_points"] or offset_key not in incumbent["operating_points"]:
            continue
        for view in LINKER_VIEWS:
            c_wah = candidate["operating_points"][offset_key][view]["whole_author_holdout_false_links"]
            i_wah = incumbent["operating_points"][offset_key][view]["whole_author_holdout_false_links"]
            denom = max(1, candidate["operating_points"][offset_key][view]["queries"])
            if c_wah > i_wah:
                feasible = False
                penalty += 2.0 * (c_wah - i_wah) / denom
    c_ns = candidate["operating_points"]["0"]["overall"]["no_safe_target_false_links"]
    i_ns = incumbent["operating_points"]["0"]["overall"]["no_safe_target_false_links"]
    if c_ns > i_ns:
        feasible = False
        penalty += 2.0 * (c_ns - i_ns) / max(1, candidate["operating_points"]["0"]["overall"]["queries"])

    return base_loss + penalty, feasible


def paired_family_seed_bootstrap(
    cand_family_matrix: np.ndarray,
    inc_family_matrix: np.ndarray,
    family_denominators: np.ndarray | None,
    *,
    draws: int = DEFAULT_LINKER_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_LINKER_BOOTSTRAP_SEED,
    lower_quantile: float = 0.025,
) -> dict[str, Any]:
    """Crossed paired multinomial bootstrap over surname families and fit seeds.

    ``cand_family_matrix`` and ``inc_family_matrix`` have shape ``(n_seeds, n_families)``.
    When ``family_denominators`` is None, resamples per-seed sums (count deltas);
    otherwise resamples ratio deltas ``sum(diff) / sum(denom)``.
    """
    cand = np.asarray(cand_family_matrix, dtype=np.float64)
    inc = np.asarray(inc_family_matrix, dtype=np.float64)
    if cand.shape != inc.shape or cand.ndim != 2:
        raise ValueError(f"Mismatched paired bootstrap matrices: {cand.shape} vs {inc.shape}")
    n_seeds, n_families = cand.shape
    diff = cand - inc
    rng = np.random.default_rng(seed)
    fam_w = rng.multinomial(n_families, np.full(n_families, 1.0 / n_families), size=draws)
    seed_w = rng.multinomial(n_seeds, np.full(n_seeds, 1.0 / n_seeds), size=draws)
    numerators = ((fam_w @ diff.T) * seed_w).sum(axis=1)
    if family_denominators is None:
        resampled = numerators / float(n_seeds)
        by_seed = diff.sum(axis=1)
    else:
        den = np.asarray(family_denominators, dtype=np.float64)
        denom_sum = (fam_w @ den) * float(n_seeds)
        safe_denom = np.where(denom_sum > 0.0, denom_sum, 1.0)
        resampled = np.where(denom_sum > 0.0, numerators / safe_denom, 0.0)
        total_den = float(den.sum())
        by_seed = diff.sum(axis=1) / total_den if total_den > 0.0 else np.zeros(n_seeds)
    ci_low, ci_high = np.quantile(resampled, [0.025, 0.975]).tolist()
    lower_bound = ci_low if lower_quantile == 0.025 else float(np.quantile(resampled, lower_quantile))
    return {
        "mean_delta": float(np.mean(by_seed)),
        "ci_95": [float(ci_low), float(ci_high)],
        "lower_quantile": float(lower_quantile),
        "lower_bound": float(lower_bound),
        "improved_seeds": int(np.sum(by_seed > 0.0)),
        "by_seed": [float(v) for v in by_seed],
    }


def evaluate_replacement_gate(
    *,
    candidate_seeds: Sequence[Mapping[str, Any]],
    incumbent_seeds: Sequence[Mapping[str, Any]],
    pool: LinkerFitPool,
    fastplan_eligible: bool,
    prefix_refit_parity: bool,
    bootstrap_draws: int = DEFAULT_LINKER_BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DEFAULT_LINKER_BOOTSTRAP_SEED,
    n_finalists: int = 1,
) -> dict[str, Any]:
    """Evaluate the Partition-B repeated-CV replacement gate for one confirmed challenger."""
    if n_finalists <= 0:
        raise ValueError(f"n_finalists must be positive, got {n_finalists!r}")
    n_seeds = len(candidate_seeds)
    required_wins = math.ceil(0.8 * n_seeds)

    ret_denom = np.bincount(pool.family_ids_per_query[pool.query_has_retrieved_positive], minlength=pool.n_families)
    top1_boot = paired_family_seed_bootstrap(
        np.asarray([row["family_top1_hits"] for row in candidate_seeds]),
        np.asarray([row["family_top1_hits"] for row in incumbent_seeds]),
        ret_denom,
        draws=bootstrap_draws,
        seed=bootstrap_seed,
        lower_quantile=0.025 / float(n_finalists),
    )

    def _pooled_le(offset_key: str, scope: str, metric: str) -> bool:
        c_sum = math.fsum(float(row["operating_points"][offset_key][scope][metric]) for row in candidate_seeds)
        i_sum = math.fsum(float(row["operating_points"][offset_key][scope][metric]) for row in incumbent_seeds)
        eps = 1e-15 if metric == "conservative_cost" else 0.0
        return c_sum <= i_sum + eps

    def _ci_not_strictly_positive(offset_key: str, scope: str, fam_key: str, *, ratio: bool = False) -> dict[str, Any]:
        denom = (
            np.asarray(incumbent_seeds[0]["operating_points"][offset_key][scope]["family_queries"], dtype=np.float64)
            if ratio
            else None
        )
        boot = paired_family_seed_bootstrap(
            np.asarray([row["operating_points"][offset_key][scope][fam_key] for row in candidate_seeds]),
            np.asarray([row["operating_points"][offset_key][scope][fam_key] for row in incumbent_seeds]),
            denom,
            draws=bootstrap_draws,
            seed=bootstrap_seed,
        )
        return boot

    checks: dict[str, bool] = {
        "top1_improved_seeds": top1_boot["improved_seeds"] >= required_wins,
        "top1_ci_lower_above_zero": top1_boot["lower_bound"] > 0.0,
        "exact_count_match_full_name": all(
            bool(row["operating_points"]["0"]["full_name"].get("exact_count_match")) for row in candidate_seeds
        ),
        "exact_count_match_initial_only": all(
            bool(row["operating_points"]["0"]["initial_only"].get("exact_count_match")) for row in candidate_seeds
        ),
        "wah_full_name": _pooled_le("0", "full_name", "whole_author_holdout_false_links"),
        "wah_initial_only": _pooled_le("0", "initial_only", "whole_author_holdout_false_links"),
        "no_safe_target": _pooled_le("0", "overall", "no_safe_target_false_links"),
        "cost_full_name": _pooled_le("0", "full_name", "conservative_cost"),
        "cost_initial_only": _pooled_le("0", "initial_only", "conservative_cost"),
        "fastplan_eligible": bool(fastplan_eligible),
        "prefix_refit_parity": bool(prefix_refit_parity),
    }

    diagnostics: dict[str, Any] = {"top1_bootstrap": top1_boot}
    # Disjoint safe-target harms at 0 pp: fail only if paired family-seed 95% CI lies strictly above zero.
    for key, fam_key in (
        ("wrong_candidate_links", "family_wrong_cand"),
        ("unscored_safe_links", "family_unscored_safe"),
    ):
        boot = _ci_not_strictly_positive("0", "overall", fam_key, ratio=False)
        diagnostics[f"zero_pp_{key}_bootstrap"] = boot
        checks[f"{key}_ci_ok"] = boot["ci_95"][0] <= 0.0

    # +-2 pp robustness: fail only if paired family-seed 95% CI lies strictly above zero.
    for offset_key, label in (("-2", "minus2"), ("2", "plus2")):
        if offset_key not in candidate_seeds[0]["operating_points"]:
            continue
        for view in LINKER_VIEWS:
            wah_boot = _ci_not_strictly_positive(offset_key, view, "family_wah", ratio=False)
            cost_boot = _ci_not_strictly_positive(offset_key, view, "family_cost_num", ratio=True)
            diagnostics[f"{label}_wah_{view}_bootstrap"] = wah_boot
            diagnostics[f"{label}_cost_{view}_bootstrap"] = cost_boot
            checks[f"{label}_wah_{view}_ci_ok"] = wah_boot["ci_95"][0] <= 0.0
            checks[f"{label}_cost_{view}_ci_ok"] = cost_boot["ci_95"][0] <= 0.0

    mean_cost_0pp = (
        math.fsum(float(row["operating_points"]["0"]["overall"]["conservative_cost"]) for row in candidate_seeds)
        / n_seeds
    )
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "mean_overall_cost_0pp": mean_cost_0pp,
        "diagnostics": diagnostics,
    }


def _fit_with_tree_iterations(
    pool: LinkerFitPool,
    train_rows: np.ndarray,
    params: Mapping[str, Any],
    *,
    n_estimators: int,
    seed: int,
    n_jobs: int,
) -> tuple[Booster, dict[int, int]]:
    fit_params = {k: v for k, v in params.items() if k not in {"seed", "random_state"} and not k.endswith("_seed")}
    fit_params["n_estimators"] = int(n_estimators)
    clf = _build_classic_classifier(fit_params, n_jobs=n_jobs, random_state=seed)
    iteration_for_tree: dict[int, int] = {}

    def _record(env: Any) -> None:
        trees = int(env.model.num_trees())
        if trees > 0:
            iteration_for_tree.setdefault(trees, int(env.iteration) + 1)

    clf.fit(
        pool.matrix[train_rows],
        pool.labels[train_rows],
        sample_weight=pool.sample_weight[train_rows],
        callbacks=[_record],
    )
    return clf.booster_, iteration_for_tree


def _checkpoint_oof_predictions(
    pool: LinkerFitPool,
    family_assignment: Sequence[int],
    params: Mapping[str, Any],
    *,
    checkpoints: Sequence[int],
    n_folds: int,
    seed: int,
    n_jobs: int,
) -> tuple[dict[int, np.ndarray], dict[int, list[dict[str, int | None]]], dict[int, int]]:
    """Fit each fold once to ``max(checkpoints)`` and score every prefix checkpoint."""
    max_rounds = max(checkpoints)
    oof_by_round = {step: np.empty(len(pool.labels), dtype=np.float64) for step in checkpoints}
    stats_by_round: dict[int, list[dict[str, int | None]]] = {step: [] for step in checkpoints}
    realized_by_round: dict[int, int] = {step: 0 for step in checkpoints}

    for fold in range(n_folds):
        train_rows, held_rows = pool.fold_masks(family_assignment, fold)
        booster, iter_for_tree = _fit_with_tree_iterations(
            pool, train_rows, params, n_estimators=max_rounds, seed=seed, n_jobs=n_jobs
        )
        # Map requested boosting round -> realized tree count in this fold.
        iter_values = list(iter_for_tree.values())
        x_held = pool.matrix[held_rows]
        sigmoid = float(booster.params.get("sigmoid", 1.0))
        raw = np.zeros(len(held_rows), dtype=np.float64)
        prev_trees = 0
        for step in checkpoints:
            realized = (
                int(np.searchsorted(iter_values, step, side="right")) if iter_values else int(booster.num_trees())
            )
            if realized > prev_trees:
                raw += np.asarray(
                    booster.predict(
                        x_held,
                        start_iteration=prev_trees,
                        num_iteration=realized - prev_trees,
                        raw_score=True,
                        num_threads=n_jobs,
                    ),
                    dtype=np.float64,
                )
                prev_trees = realized
            with np.errstate(over="ignore"):
                probs = 1.0 / (1.0 + np.exp(-sigmoid * raw))
            oof_by_round[step][held_rows] = probs
            trees, total_leaves, max_leaves, distinct_thresholds, max_per_feat = _fitted_forest_stats(
                booster, num_iteration=max(1, realized)
            )
            stats_by_round[step].append(
                {
                    "num_trees": trees,
                    "total_leaves": total_leaves,
                    "max_leaves": max_leaves,
                    "distinct_thresholds": distinct_thresholds,
                    "max_thresholds_per_feature": max_per_feat,
                }
            )
            realized_by_round[step] = max(realized_by_round[step], int(trees or 0))
    return oof_by_round, stats_by_round, realized_by_round


def _oof_single_recipe(
    pool: LinkerFitPool,
    family_assignment: Sequence[int],
    params: Mapping[str, Any],
    *,
    n_folds: int,
    seed: int,
    n_jobs: int,
) -> np.ndarray:
    oof = np.empty(len(pool.labels), dtype=np.float64)
    n_estimators = int(params["n_estimators"])
    for fold in range(n_folds):
        train_rows, held_rows = pool.fold_masks(family_assignment, fold)
        booster, _ = _fit_with_tree_iterations(
            pool, train_rows, params, n_estimators=n_estimators, seed=seed, n_jobs=n_jobs
        )
        oof[held_rows] = np.asarray(booster.predict(pool.matrix[held_rows], num_threads=n_jobs), dtype=np.float64)
    return oof


def _tree_arrays_sha256(model_text: str) -> str:
    start = model_text.index("Tree=0\n")
    end = model_text.index("end of trees")
    return hashlib.sha256(model_text[start:end].strip().encode("utf-8")).hexdigest()


def _verify_full_pool_refit(
    pool: LinkerFitPool,
    params: Mapping[str, Any],
    *,
    long_rounds: int,
    seed: int,
    n_jobs: int,
    min_trees: int = MIN_BATCH_PLAN_TREES,
    min_max_leaves: int = MIN_BATCH_PLAN_LEAVES,
) -> dict[str, Any]:
    """Verify FastPlan budgets and exact prefix-vs-refit parity on the full fit pool."""
    fit_rows = np.flatnonzero(pool.gold_scored)
    selected_rounds = int(params["n_estimators"])
    long_booster, iter_for_tree = _fit_with_tree_iterations(
        pool, fit_rows, params, n_estimators=max(long_rounds, selected_rounds), seed=seed, n_jobs=n_jobs
    )
    iter_values = list(iter_for_tree.values())
    realized = (
        int(np.searchsorted(iter_values, selected_rounds, side="right"))
        if iter_values
        else int(long_booster.num_trees())
    )
    prefix_text = long_booster.model_to_string(num_iteration=max(1, realized))
    prefix_probs = np.asarray(
        long_booster.predict(pool.matrix, num_iteration=max(1, realized), num_threads=n_jobs), dtype=np.float64
    )

    refit_booster, _ = _fit_with_tree_iterations(
        pool, fit_rows, params, n_estimators=selected_rounds, seed=seed, n_jobs=n_jobs
    )
    refit_text = refit_booster.model_to_string()
    refit_probs = np.asarray(refit_booster.predict(pool.matrix, num_threads=n_jobs), dtype=np.float64)

    fastplan_ok = True
    structure: dict[str, int] | None = None
    try:
        structure = validate_linker_fast_plan_budgets(refit_booster, min_trees=min_trees, min_max_leaves=min_max_leaves)
    except ValueError:
        fastplan_ok = False
        trees, total_leaves, max_leaves, distinct_thresholds, max_per_feat = _fitted_forest_stats(refit_booster)
        structure = {
            "num_trees": int(trees or 0),
            "total_leaves": int(total_leaves or 0),
            "max_leaves": int(max_leaves or 0),
            "distinct_thresholds": int(distinct_thresholds or 0),
            "max_thresholds_per_feature": int(max_per_feat or 0),
        }

    prob_exact = bool(np.array_equal(prefix_probs, refit_probs))
    tree_exact = _tree_arrays_sha256(prefix_text) == _tree_arrays_sha256(refit_text)
    return {
        "fastplan_eligible": fastplan_ok,
        "prefix_refit_probability_exact": prob_exact,
        "prefix_refit_tree_arrays_exact": tree_exact,
        "prefix_refit_parity": prob_exact and tree_exact,
        "structure": structure,
    }


def _fold_stats_fastplan_ok(fold_stats: Sequence[Mapping[str, int | None]]) -> bool:
    for row in fold_stats:
        ml = row["max_leaves"]
        dt = row["distinct_thresholds"]
        mf = row["max_thresholds_per_feature"]
        if ml is None or dt is None or mf is None:
            return False
        if (
            ml > MAX_FAST_PLAN_LEAVES
            or mf > MAX_FAST_PLAN_THRESHOLDS_PER_FEATURE
            or dt > MAX_BATCH_PLAN_TOTAL_THRESHOLDS
        ):
            return False
    return True


def tune_linker_ranker(
    fit_pool_df: pd.DataFrame,
    *,
    feature_columns: Sequence[str],
    incumbent_params: Mapping[str, Any],
    archived_cutoffs: tuple[float, float] = DEFAULT_LINKER_ARCHIVED_CUTOFFS,
    n_iter: int = 40,
    max_trees: int = DEFAULT_LINKER_MAX_TREES,
    prefix_checkpoints: Sequence[int] | None = None,
    confirm_seeds: Sequence[int] = DEFAULT_LINKER_CONFIRM_SEEDS,
    confirm_top_k: int = 6,
    n_folds: int = 5,
    search_seed: int = 42,
    n_jobs: int = DEFAULT_CLASSIC_N_JOBS,
    retrieval_top_k: int = DEFAULT_RETRIEVAL_TOP_K,
    bootstrap_draws: int = DEFAULT_LINKER_BOOTSTRAP_DRAWS,
    min_trees_for_fastplan: int = MIN_BATCH_PLAN_TREES,
    min_max_leaves_for_fastplan: int = MIN_BATCH_PLAN_LEAVES,
    min_confirm_seeds: int = DEFAULT_MIN_CONFIRM_SEEDS,
    search_space: Mapping[str, Any] | None = None,
    pairwise_bundle_binding_digest: str | None = None,
    fit_pool_task_content_sha256: str | None = None,
    incumbent_variant: str = "incumbent",
    incumbent_requires_recalibration: bool = False,
    incumbent_primary_seed: int = 13,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run guarded linker hyperopt and return ``(candidate_target, tuning_report, provisional_cutoffs)``.

    Never finalizes a production bundle; any winning challenger is emitted with
    ``status="candidate_requires_cutoff_recalibration"`` and provisional cutoffs.
    """
    from hyperopt import STATUS_OK, Trials, fmin, tpe

    if n_iter <= 0:
        raise ValueError(f"n_iter must be positive, got {n_iter!r}")
    if confirm_top_k <= 0:
        raise ValueError(f"confirm_top_k must be positive, got {confirm_top_k!r}")
    seeds = tuple(int(s) for s in confirm_seeds)
    if len(seeds) < min_confirm_seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"confirm_seeds must contain at least {min_confirm_seeds} distinct integers, got {seeds!r}")

    pool = LinkerFitPool.from_dataframe(fit_pool_df, feature_columns, retrieval_top_k=retrieval_top_k)
    if pool.n_families <= n_folds:
        raise ValueError(
            f"Need more than {n_folds} surname families so Partition B differs from Partition A; got {pool.n_families}"
        )
    checkpoints = resolve_prefix_checkpoints(max_trees, prefix_checkpoints)
    part_a, loss_a = assign_balanced_family_folds(pool.family_balance, n_folds=n_folds, seed=search_seed)
    part_b, loss_b = assign_balanced_family_folds(
        pool.family_balance, n_folds=n_folds, seed=search_seed + 10_000, previous=part_a
    )
    distinctness = partition_distinctness(part_a, part_b)
    if distinctness["adjusted_rand_index"] >= 0.99:
        ari = distinctness["adjusted_rand_index"]
        raise ValueError(f"Confirmation Partition B collapsed onto search Partition A (ARI={ari:.3f})")

    # Evaluate incumbent on Partition A (search reference at seeds[0]) and Partition B (all confirm_seeds).
    inc_a_oof = _oof_single_recipe(pool, part_a, incumbent_params, n_folds=n_folds, seed=seeds[0], n_jobs=n_jobs)
    inc_a_eval = evaluate_oof_linker_predictions(pool, inc_a_oof, archived_cutoffs=archived_cutoffs)

    inc_b_evals: list[dict[str, Any]] = []
    for seed in seeds:
        inc_b_oof = _oof_single_recipe(pool, part_b, incumbent_params, n_folds=n_folds, seed=seed, n_jobs=n_jobs)
        inc_b_evals.append(evaluate_oof_linker_predictions(pool, inc_b_oof, archived_cutoffs=archived_cutoffs))

    space = dict(default_linker_search_space() if search_space is None else search_space)

    def _objective(raw_params: dict[str, Any]) -> dict[str, Any]:
        params = {k: intify(v) for k, v in raw_params.items()}
        params.setdefault("max_depth", -1)
        params.setdefault("subsample_freq", 1)
        oof_by_round, stats_by_round, _ = _checkpoint_oof_predictions(
            pool,
            part_a,
            params,
            checkpoints=checkpoints,
            n_folds=n_folds,
            seed=seeds[0],
            n_jobs=n_jobs,
        )
        curve: list[dict[str, Any]] = []
        best_choice: dict[str, Any] | None = None
        for step in checkpoints:
            fp_ok = _fold_stats_fastplan_ok(stats_by_round[step])
            ev = evaluate_oof_linker_predictions(
                pool,
                oof_by_round[step],
                archived_cutoffs=archived_cutoffs,
                target_link_counts=inc_a_eval["archived_links"],
            )
            loss, feasible = linker_search_objective(ev, inc_a_eval)
            effective_loss = loss if fp_ok else loss + 10.0
            point = {
                "n_estimators": step,
                "loss": effective_loss,
                "raw_loss": loss,
                "feasible": feasible and fp_ok,
                "fastplan_ok": fp_ok,
                "verified_top1_rate": ev["verified_top1_rate"],
                "overall_cost_0pp": ev["operating_points"]["0"]["overall"]["conservative_cost"],
            }
            curve.append(point)
            if best_choice is None or effective_loss < best_choice["loss"]:
                best_choice = point
        assert best_choice is not None
        selected_rounds = int(best_choice["n_estimators"])
        return {
            "loss": float(best_choice["loss"]),
            "status": STATUS_OK,
            "feasible": bool(best_choice["feasible"]),
            "selected_n_estimators": selected_rounds,
            "verified_top1_rate": float(best_choice["verified_top1_rate"]),
            "overall_cost_0pp": float(best_choice["overall_cost_0pp"]),
            "params": params | {"n_estimators": selected_rounds},
            "prefix_curve": curve,
        }

    trials = Trials()
    fmin(
        fn=_objective,
        space=space,
        algo=tpe.suggest,
        max_evals=n_iter,
        trials=trials,
        rstate=np.random.default_rng(search_seed),
    )

    # Deduplicate search finalists (prefer feasible trials first, then lowest search loss).
    ranked_trials = sorted(trials.results, key=lambda r: (not bool(r["feasible"]), float(r["loss"])))
    finalists: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    seen_param_digests: set[str] = set()
    for result in ranked_trials:
        params = dict(result["params"])
        key = canonical_linker_params_digest(params, features=pool.feature_columns, retrieval_top_k=retrieval_top_k)
        if key in seen_param_digests:
            continue
        seen_param_digests.add(key)
        finalists.append((f"linker_search_{len(finalists) + 1}", params, result))
        if len(finalists) == confirm_top_k:
            break

    confirmed_records: list[dict[str, Any]] = []
    passing_records: list[dict[str, Any]] = []
    for name, params, trial_meta in finalists:
        cand_b_evals: list[dict[str, Any]] = []
        for seed, inc_b in zip(seeds, inc_b_evals, strict=True):
            cand_oof = _oof_single_recipe(pool, part_b, params, n_folds=n_folds, seed=seed, n_jobs=n_jobs)
            cand_b_evals.append(
                evaluate_oof_linker_predictions(
                    pool,
                    cand_oof,
                    archived_cutoffs=archived_cutoffs,
                    target_link_counts=inc_b["archived_links"],
                )
            )
        refit_check = _verify_full_pool_refit(
            pool,
            params,
            long_rounds=max_trees,
            seed=seeds[0],
            n_jobs=n_jobs,
            min_trees=min_trees_for_fastplan,
            min_max_leaves=min_max_leaves_for_fastplan,
        )
        gate = evaluate_replacement_gate(
            candidate_seeds=cand_b_evals,
            incumbent_seeds=inc_b_evals,
            pool=pool,
            fastplan_eligible=refit_check["fastplan_eligible"],
            prefix_refit_parity=refit_check["prefix_refit_parity"],
            bootstrap_draws=bootstrap_draws,
            n_finalists=len(finalists),
        )
        full_cuts = [float(row["operating_points"]["0"]["full_name"]["threshold"]) for row in cand_b_evals]
        init_cuts = [float(row["operating_points"]["0"]["initial_only"]["threshold"]) for row in cand_b_evals]
        record = {
            "name": name,
            "params": params,
            "search_loss": float(trial_meta["loss"]),
            "search_feasible": bool(trial_meta["feasible"]),
            "partition_b_gate": gate,
            "full_pool_refit": refit_check,
            "provisional_cutoffs_by_seed": {
                "seeds": list(seeds),
                "full_name": full_cuts,
                "initial_only": init_cuts,
            },
            "provisional_cutoffs_median": {
                "t_full": float(np.median(full_cuts)),
                "t_init": float(np.median(init_cuts)),
            },
        }
        confirmed_records.append(record)
        if gate["passed"]:
            passing_records.append(record)

    if passing_records:
        winner = min(
            passing_records,
            key=lambda rec: (
                rec["partition_b_gate"]["mean_overall_cost_0pp"],
                -rec["partition_b_gate"]["diagnostics"]["top1_bootstrap"]["mean_delta"],
                int(rec["params"]["n_estimators"]),
            ),
        )
        replaced = True
        selected_name = winner["name"]
        selected_params = dict(winner["params"])
        selected_primary_seed = seeds[0]
        provisional_t_full = winner["provisional_cutoffs_median"]["t_full"]
        provisional_t_init = winner["provisional_cutoffs_median"]["t_init"]
        provisional_by_seed = winner["provisional_cutoffs_by_seed"]
    else:
        replaced = False
        selected_name = "incumbent"
        selected_params = dict(incumbent_params)
        selected_primary_seed = int(incumbent_primary_seed)
        provisional_t_full = float(archived_cutoffs[0])
        provisional_t_init = float(archived_cutoffs[1])
        provisional_by_seed = None

    requires_recalibration = replaced or bool(incumbent_requires_recalibration)
    params_digest = canonical_linker_params_digest(
        selected_params,
        features=pool.feature_columns,
        retrieval_top_k=retrieval_top_k,
        random_state=selected_primary_seed,
        pairwise_bundle_binding_digest=pairwise_bundle_binding_digest,
        fit_pool_task_content_sha256=fit_pool_task_content_sha256,
    )
    resolved_params = resolved_classic_classifier_params(selected_params, random_state=selected_primary_seed)

    provisional_cutoffs = {
        "status": "provisional",
        "warning": (
            "Provisional OOF link-rate-matched cutoffs for review only. "
            "Do NOT pass these to production finalization without independent cutoff calibration."
        ),
        "selected_candidate": selected_name,
        "replaced_incumbent": replaced,
        "params_digest": params_digest,
        "pairwise_bundle_binding_digest": pairwise_bundle_binding_digest,
        "fit_pool_task_content_sha256": fit_pool_task_content_sha256,
        "t_full": provisional_t_full,
        "t_init": provisional_t_init,
        "by_seed": provisional_by_seed,
    }

    candidate_target: dict[str, Any] = {
        "feature_count": len(pool.feature_columns),
        "features": list(pool.feature_columns),
        "metrics": {},
        "params": selected_params,
        "status": CANDIDATE_RECALIBRATION_STATUS if requires_recalibration else "production",
        "variant": f"tuned_{selected_name}" if replaced else incumbent_variant,
        "tuning_metadata": {
            "selected_candidate": selected_name,
            "replaced_incumbent": replaced,
            "cutoffs_recalibration_required": requires_recalibration,
            "params_digest": params_digest,
            "resolved_params": resolved_params,
            "primary_seed": selected_primary_seed,
            "pairwise_bundle_binding_digest": pairwise_bundle_binding_digest,
            "fit_pool_task_content_sha256": fit_pool_task_content_sha256,
            "provisional_matched_cutoffs": {"t_full": provisional_t_full, "t_init": provisional_t_init},
        },
    }

    tuning_report: dict[str, Any] = {
        "selected_candidate": selected_name,
        "replaced_incumbent": replaced,
        "params_digest": params_digest,
        "n_iter": int(n_iter),
        "max_trees": int(max_trees),
        "prefix_checkpoints": list(checkpoints),
        "confirm_seeds": list(seeds),
        "confirm_top_k": int(confirm_top_k),
        "n_folds": int(n_folds),
        "search_seed": int(search_seed),
        "archived_cutoffs": {"t_full": float(archived_cutoffs[0]), "t_init": float(archived_cutoffs[1])},
        "partitions": {
            "n_families": pool.n_families,
            "n_queries": pool.n_queries,
            "partition_a_balance_loss": loss_a,
            "partition_b_balance_loss": loss_b,
            "distinctness": distinctness,
        },
        "incumbent_partition_a": {
            "verified_top1_rate": inc_a_eval["verified_top1_rate"],
            "weighted_logloss": inc_a_eval["weighted_logloss"],
            "overall_cost_0pp": inc_a_eval["operating_points"]["0"]["overall"]["conservative_cost"],
        },
        "incumbent_partition_b_mean": {
            "verified_top1_rate": float(np.mean([r["verified_top1_rate"] for r in inc_b_evals])),
            "weighted_logloss": float(np.mean([r["weighted_logloss"] for r in inc_b_evals])),
            "overall_cost_0pp": float(
                np.mean([r["operating_points"]["0"]["overall"]["conservative_cost"] for r in inc_b_evals])
            ),
        },
        "passing_candidate_count": len(passing_records),
        "finalists": confirmed_records,
        "provisional_cutoffs": provisional_cutoffs,
    }
    return candidate_target, tuning_report, provisional_cutoffs
