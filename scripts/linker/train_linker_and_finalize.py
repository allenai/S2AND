"""Fit a linker on frozen tasks and finalize a calibrated production bundle."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import tempfile
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from s2and import feature_port  # noqa: E402
from s2and.arrow_inputs import ArrowDataset  # noqa: E402
from s2and.incremental_linking.array_validation import as_retrieval_rank_uint16_1d  # noqa: E402
from s2and.incremental_linking.artifact import (  # noqa: E402
    save_incremental_linking_artifact,
)
from s2and.incremental_linking.contracts import DEFAULT_RETRIEVAL_TOP_K, canonical_json_digest  # noqa: E402
from s2and.incremental_linking.features import (  # noqa: E402
    assemble_linker_feature_matrix,
    promoted_linker_feature_columns,
)
from s2and.incremental_linking.linker_pairwise import LinkerCandidateBatch  # noqa: E402
from s2and.incremental_linking.policy import (  # noqa: E402
    NAME_COUNTS_MANIFEST_SHA256_FIELD,
    PROMOTED_LINKER_MODEL_SUPPRESS_ORCID,
    require_arrow_name_counts_index_for_clusterer,
)
from s2and.incremental_linking.retrieval import build_linker_retrieval_batch_from_labeled_plan  # noqa: E402
from s2and.incremental_linking.row_features import build_promoted_non_pairwise_row_features  # noqa: E402
from s2and.incremental_linking.runtime import (  # noqa: E402
    _constraint_disallow_veto_signal,
    _constraint_row_signals,
    compute_candidate_batch_pairwise_model_and_aggregate_stats,
)
from s2and.incremental_linking_training.data_loading import load_clusterer  # noqa: E402
from s2and.incremental_linking_training.fit import fit_linker  # noqa: E402
from s2and.incremental_linking_training.gate import WEIGHTED_ERROR_WEIGHTS, cutoff_gate_config  # noqa: E402
from s2and.incremental_linking_training.ranker import (  # noqa: E402
    PROMOTED_NON_PAIRWISE_COLUMNS,
    PROMOTED_PAIRWISE_COLUMNS,
    SUPPORTED_PROMOTED_FEATURE_COLUMNS,
    canonical_linker_params_digest,
)
from s2and.incremental_linking_training.tune import (  # noqa: E402
    CANDIDATE_RECALIBRATION_STATUS,
    CONSTRAINT_DISALLOW_VETOED_COLUMN,
    DEFAULT_LINKER_ARCHIVED_CUTOFFS,
    DEFAULT_LINKER_CONFIRM_SEEDS,
    DEFAULT_LINKER_MAX_TREES,
    tune_linker_ranker,
)
from s2and.model import Clusterer  # noqa: E402
from s2and.production_bundle import finalize_production_bundle  # noqa: E402
from s2and.production_bundle_contract import COMPLETE_MANIFEST_FILES  # noqa: E402
from s2and.production_model import load_production_model, pairwise_bundle_binding  # noqa: E402
from s2and.production_training_contract import (  # noqa: E402
    INTEGER_OFFICIAL_METRIC_KEYS,
    SUPPORTED_OFFICIAL_METRIC_KEYS,
    load_packaged_artifact_authority,
)
from s2and.runtime import build_runtime_context  # noqa: E402
from s2and.rust_calls import get_constraint_labels_index_arrays_rust  # noqa: E402
from scripts.common.arrow_roots import read_json_object  # noqa: E402
from scripts.common.block_roles import (  # noqa: E402
    BLOCK_BINDINGS_FIELD,
    BlockRoles,
    load_block_roles,
)
from scripts.common.linker_seeds import (  # noqa: E402
    PRODUCTION_MAX_EXEMPLARS,
    members_by_component,
    read_frozen_seeds,
)
from scripts.common.stage0_invariants import (  # noqa: E402
    fit_pool_task_content_digest,
    require_fit_pool_coverage,
    require_linker_input_binding,
    require_linker_input_receipt,
    require_linker_task_binding,
)

DEFAULT_TOTAL_RAM_BYTES = 48 * 1024**3
# LightGBM handles NaN natively: no model input fills a missing value.
PRODUCTION_PAIRWISE_MODEL_NAN_POLICY = "preserve"
PRODUCTION_PAIRWISE_AGGREGATE_NAN_POLICY = "skip_missing"
PRODUCTION_ROW_NAN_POLICY = "missing_as_nan"
LINKER_STAGING_DIRNAME = ".incremental_linker_staging"


@dataclass
class ArrowRustDatasetContext:
    """Arrow-only dataset state shared across linker row tables for one dataset."""

    dataset_name: str
    row_component_scope: str
    pairwise_component_scope: str
    runtime_context: Any
    arrow_dataset: ArrowDataset
    component_members: dict[str, tuple[str, ...]]
    cluster_seeds_require: dict[str, str]
    cluster_seeds_disallow: frozenset[tuple[str, str]]
    max_block_component_size: int
    # Every shard of the dataset plans against the same components; these are
    # built at the first shard and reused, instead of rereading and refeaturizing
    # every member per shard.
    shard_query_signature_ids: frozenset[str] = frozenset()
    labeled_planner: Any = None
    featurizer: Any = None
    featurizer_signature_index: dict[str, int] | None = None


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def _require_finite_metric_values(
    value: Any,
    *,
    path: str,
    context: str,
    error_type: type[Exception],
) -> None:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            _require_finite_metric_values(
                nested,
                path=f"{path}.{key}",
                context=context,
                error_type=error_type,
            )
    elif isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise error_type(f"{context} {path} must be numeric, got {value!r}")
    elif not math.isfinite(float(value)):
        raise error_type(f"{context} {path} must be finite, got {value!r}")


def _load_target(path: Path) -> dict[str, Any]:
    target = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(target, dict):
        raise ValueError(f"Promoted target must be a JSON object in {path}")
    raw_features = target.get("features")
    if not isinstance(raw_features, list) or any(
        not isinstance(feature, str) or not feature for feature in raw_features
    ):
        raise ValueError(f"Promoted target features must be a list of nonempty strings in {path}")
    feature_count = target.get("feature_count")
    if isinstance(feature_count, bool) or not isinstance(feature_count, int) or feature_count < 0:
        raise ValueError(f"Promoted target feature_count must be a nonnegative integer in {path}")
    features = tuple(raw_features)
    if len(features) != feature_count:
        raise ValueError(f"Promoted target feature_count mismatch in {path}")
    if len(features) != len(set(features)):
        raise ValueError(f"Promoted target contains duplicate features in {path}")
    unknown_pw = sorted(
        feature for feature in features if feature.startswith("pw_") and feature not in PROMOTED_PAIRWISE_COLUMNS
    )
    unknown_non_pw = sorted(
        feature
        for feature in features
        if not feature.startswith("pw_") and feature not in PROMOTED_NON_PAIRWISE_COLUMNS
    )
    if unknown_pw or unknown_non_pw:
        raise ValueError(f"Promoted target contains unknown features: {unknown_pw[:5] + unknown_non_pw[:5]}")
    unsupported = sorted(set(features) - SUPPORTED_PROMOTED_FEATURE_COLUMNS)
    if unsupported:
        raise ValueError(f"Promoted target contains unsupported features: {unsupported[:5]}")
    expected_features = promoted_linker_feature_columns()
    if features != expected_features:
        raise ValueError(
            "Promoted target features must exactly match promoted_linker_feature_columns() "
            f"in canonical order in {path}"
        )
    params = target.get("params")
    if not isinstance(params, Mapping) or not params:
        raise ValueError(f"Promoted target params must be a nonempty object in {path}")
    n_estimators = params.get("n_estimators")
    if isinstance(n_estimators, bool) or not isinstance(n_estimators, int) or n_estimators <= 0:
        raise ValueError(f"Promoted target params.n_estimators must be a positive integer in {path}")
    metrics = target.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ValueError(f"Promoted target metrics must be an object in {path}")
    _require_finite_metric_values(
        metrics,
        path="metrics",
        context="Promoted target metric",
        error_type=ValueError,
    )
    unknown_metrics = sorted(set(metrics) - SUPPORTED_OFFICIAL_METRIC_KEYS)
    if unknown_metrics:
        raise ValueError(f"Promoted target contains unknown metric keys: {unknown_metrics}")
    for key in INTEGER_OFFICIAL_METRIC_KEYS & set(metrics):
        value = metrics[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Promoted target metric metrics.{key} must be a nonnegative integer")
    weights = metrics.get("weighted_average_error_weights")
    if weights is not None:
        if not isinstance(weights, Mapping) or dict(weights) != dict(WEIGHTED_ERROR_WEIGHTS):
            raise ValueError(
                "Promoted target metric metrics.weighted_average_error_weights "
                f"must equal {dict(WEIGHTED_ERROR_WEIGHTS)}"
            )
    if metrics and set(metrics) != SUPPORTED_OFFICIAL_METRIC_KEYS:
        raise ValueError(
            "Promoted target metrics must be empty or contain the complete official metric set: "
            f"missing={sorted(SUPPORTED_OFFICIAL_METRIC_KEYS - set(metrics))}"
        )
    return target


def _signature_id_to_index(featurizer: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    for index, signature_id in enumerate(featurizer.signature_ids()):
        out[str(signature_id)] = int(index)
    return out


def _release_arrow_rust_dataset_context(context: ArrowRustDatasetContext) -> None:
    context.component_members.clear()
    context.labeled_planner = None
    context.featurizer = None
    context.featurizer_signature_index = None
    gc.collect()


def _dataset_labeled_planner(context: ArrowRustDatasetContext, *, n_jobs: int, max_exemplars: int) -> Any:
    """The dataset's labeled planner, which reads and featurizes its component members once."""

    if context.labeled_planner is None:
        context.labeled_planner = feature_port._require_rust_runtime().RawArrowLabeledCandidatePlanner(  # noqa: SLF001
            context.arrow_dataset.native,
            context.component_members,
            orcid_enabled=not PROMOTED_LINKER_MODEL_SUPPRESS_ORCID,
            num_threads=max(1, int(n_jobs)),
            max_exemplars=int(max_exemplars),
        )
    return context.labeled_planner


def _dataset_featurizer(
    context: ArrowRustDatasetContext,
    signature_ids: Sequence[str],
    *,
    name_tuples: frozenset[tuple[str, str]],
    n_jobs: int,
) -> tuple[Any, dict[str, int]]:
    """A featurizer covering `signature_ids`, shared by the shards of one dataset.

    A plan's signatures are its queries and members of its candidate components.
    The training loop records every shard query, so one featurizer over all
    members and queries covers every shard. Prepared features depend only on
    each signature's own rows.
    """

    def build(ids: Sequence[str]) -> Any:
        return feature_port.build_rust_featurizer_from_arrow_dataset(
            context.arrow_dataset,
            signature_ids=tuple(ids),
            name_tuples=name_tuples,
            preprocess=True,
            num_threads=max(1, int(n_jobs)),
        )

    if context.featurizer is None:
        members = (member for members in context.component_members.values() for member in members)
        covered = dict.fromkeys([*members, *sorted(context.shard_query_signature_ids), *signature_ids])
        context.featurizer = build(list(covered))
        context.featurizer_signature_index = _signature_id_to_index(context.featurizer)
    index = context.featurizer_signature_index
    assert index is not None
    if all(signature_id in index for signature_id in signature_ids):
        return context.featurizer, index
    # Direct callers outside the training loop may plan queries it never recorded.
    featurizer = build(signature_ids)
    return featurizer, _signature_id_to_index(featurizer)


def _arrow_labeled_plan_to_batch_and_row_signals(
    *,
    plan: Mapping[str, Any],
    rows: pd.DataFrame,
    signature_id_to_index: Mapping[str, int],
    row_group_ids: Sequence[int],
) -> tuple[LinkerCandidateBatch, dict[str, Any]]:
    row_count = int(plan["row_count"])
    if row_count != len(rows):
        raise ValueError(f"raw Arrow labeled plan row_count mismatch: {row_count} != {len(rows)}")
    retrieval_batch = build_linker_retrieval_batch_from_labeled_plan(
        plan, signature_id_to_index=signature_id_to_index, row_group_indices=row_group_ids
    )
    return retrieval_batch.candidate_batch, retrieval_batch.row_signals


def _resolve_arrow_rust_pair_labels(
    *,
    clusterer: Any,
    batch: LinkerCandidateBatch,
    featurizer: Any,
    n_jobs: int,
    pair_seed_bypass: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, int | float | str]]:
    """Resolve input constraints without using candidate target labels.

    Leave-one-out queries may suppress their input seed-group membership. Name
    constraints and explicit disallow pairs still apply, as they do at runtime.
    """

    pair_count = int(batch.pair_count)
    labels = np.full(pair_count, np.nan, dtype=np.float64)
    started = time.perf_counter()
    if pair_seed_bypass is None:
        pair_seed_bypass = np.zeros(pair_count, dtype=bool)
    else:
        pair_seed_bypass = np.asarray(pair_seed_bypass, dtype=bool)
    if len(pair_seed_bypass) != pair_count:
        raise ValueError(f"pair_seed_bypass length {len(pair_seed_bypass)} != pair_count {pair_count}")

    constraints_enabled = bool(getattr(clusterer, "use_default_constraints_as_supervision", True)) and pair_count > 0
    if constraints_enabled:
        labels = get_constraint_labels_index_arrays_rust(
            batch.left_signature_indices,
            batch.right_signature_indices,
            dont_merge_cluster_seeds=True,
            incremental_dont_use_cluster_seeds=False,
            num_threads=max(1, int(n_jobs)),
            featurizer=featurizer,
            suppress_orcid=PROMOTED_LINKER_MODEL_SUPPRESS_ORCID,
        )
    seed_bypass_indices = np.flatnonzero(pair_seed_bypass) if constraints_enabled else np.asarray([], dtype=np.int64)
    if len(seed_bypass_indices):
        labels[seed_bypass_indices] = get_constraint_labels_index_arrays_rust(
            batch.left_signature_indices[seed_bypass_indices],
            batch.right_signature_indices[seed_bypass_indices],
            dont_merge_cluster_seeds=True,
            incremental_dont_use_cluster_seeds=True,
            num_threads=max(1, int(n_jobs)),
            featurizer=featurizer,
            suppress_orcid=PROMOTED_LINKER_MODEL_SUPPRESS_ORCID,
        )
    return labels, {
        "constraint_pair_count": pair_count,
        "constraint_batch_calls": int(constraints_enabled),
        "constraint_seed_bypass_pair_count": int(len(seed_bypass_indices)),
        "constraint_seed_bypass_batch_calls": int(len(seed_bypass_indices) > 0),
        "constraint_seconds": round(float(time.perf_counter() - started), 3),
        "constraint_api_mode": "rust_index_arrays",
    }


def _feature_nan_policy_summary() -> dict[str, str]:
    return {
        "pairwise_model_nan_policy": PRODUCTION_PAIRWISE_MODEL_NAN_POLICY,
        "pairwise_aggregate_nan_policy": PRODUCTION_PAIRWISE_AGGREGATE_NAN_POLICY,
        "row_nan_policy": PRODUCTION_ROW_NAN_POLICY,
    }


def _arrow_row_seed_bypass_mask(
    rows: pd.DataFrame,
    *,
    cluster_seeds_require: Mapping[str, str],
) -> np.ndarray:
    """Hold out a query's actual input membership against every candidate.

    Both same-group requires and different-group disallows derive from that
    membership. Candidate truth and source annotations cannot select holdouts.
    """

    return np.fromiter(
        (str(signature_id) in cluster_seeds_require for signature_id in rows["query_signature_id"]),
        dtype=bool,
        count=len(rows),
    )


def _validate_materialized_target_features(
    frame: pd.DataFrame,
    target_features: Sequence[str],
    *,
    context: str,
) -> None:
    """Validate materialized model features while preserving numeric NaNs."""

    infinite_features: dict[str, int] = {}
    for column in target_features:
        try:
            values = pd.to_numeric(frame[str(column)], errors="raise").to_numpy(dtype=np.float64, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{context}: materialized feature {column!r} contains non-numeric values") from exc
        infinite_count = int(np.isinf(values).sum())
        if infinite_count:
            infinite_features[str(column)] = infinite_count
    if infinite_features:
        raise ValueError(f"{context}: materialized features contain infinite values: {infinite_features}")


def _rows_with_materialized_target_features(
    rows: pd.DataFrame,
    dataset_features: Mapping[str, np.ndarray],
    target_features: Sequence[str],
) -> pd.DataFrame:
    """Return rows with every target feature replaced by materialized values."""

    output = rows.reset_index(drop=True).copy()
    for column in target_features:
        output[str(column)] = dataset_features[str(column)]
    if CONSTRAINT_DISALLOW_VETOED_COLUMN in dataset_features:
        output[CONSTRAINT_DISALLOW_VETOED_COLUMN] = dataset_features[CONSTRAINT_DISALLOW_VETOED_COLUMN]
    return output


def _validate_row_signals(row_signals: Mapping[str, Any]) -> None:
    """Reject infinite row signals; NaN marks missing evidence and is valid."""

    infinite: dict[str, int] = {}
    for name, values in row_signals.items():
        if np.asarray(values).dtype == object:
            continue
        infinite_count = int(np.isinf(np.asarray(values, dtype=np.float32)).sum())
        if infinite_count:
            infinite[name] = infinite_count
    if infinite:
        raise ValueError(f"Arrow feature materialization produced infinite row signals: {infinite}")


def _assemble_promoted_feature_values(
    *,
    batch: LinkerCandidateBatch,
    target_features: Sequence[str],
    non_pairwise_features: Mapping[str, Any],
    pairwise_stats: Any,
) -> dict[str, np.ndarray]:
    """Assemble training features with the runtime assembler, one column per target feature.

    Training and inference share one assembler, so both apply the same column lookup,
    shape checks and finite-value checks to the ranker inputs.
    """

    # Training tables store the promoted schema, so the native columns must match it exactly.
    if tuple(pairwise_stats.aggregate_feature_columns) != PROMOTED_PAIRWISE_COLUMNS:
        raise ValueError("Rust pairwise aggregate column order mismatch in Arrow materialization")
    assembled = assemble_linker_feature_matrix(
        batch,
        non_pairwise_features,
        pairwise_stats=pairwise_stats,
        feature_columns=target_features,
    )
    return {column: assembled.matrix[:, index] for index, column in enumerate(assembled.feature_columns)}


def _materialize_arrow_rust_dataset_rows(
    *,
    context: ArrowRustDatasetContext,
    rows: pd.DataFrame,
    target_features: Sequence[str],
    name_tuples: frozenset[tuple[str, str]],
    clusterer: Any,
    n_jobs: int,
    total_ram_bytes: int,
    max_exemplars: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    started = time.perf_counter()
    dataset_name = context.dataset_name
    dataset_rows = rows.reset_index(drop=True)
    row_count = len(dataset_rows)
    rust_module = feature_port._require_rust_runtime()  # noqa: SLF001
    planner = _dataset_labeled_planner(context, n_jobs=n_jobs, max_exemplars=max_exemplars)
    stored_ranks = as_retrieval_rank_uint16_1d(
        "retrieval_rank",
        pd.to_numeric(dataset_rows["retrieval_rank"], errors="raise").to_numpy(),
    )
    plan_started = time.perf_counter()
    raw_plan = planner.plan(
        dataset_rows["query_signature_id"].astype(str).tolist(),
        dataset_rows["query_view"].astype(str).tolist(),
        dataset_rows["query_group_id"].astype(str).tolist(),
        dataset_rows["candidate_component_key"].astype(str).tolist(),
        stored_ranks.tolist(),
        num_threads=max(1, int(n_jobs)),
    )
    if list(raw_plan["row_component_keys"]) != dataset_rows["candidate_component_key"].tolist():
        raise ValueError(f"The feature planner changed the frozen candidate order in {dataset_name!r}")
    # The labeled planner cannot reconstruct the frozen retrieval universe.
    raw_plan = {
        **raw_plan,
        "retrieval_ranks": stored_ranks,
        "retrieval_scores": dataset_rows["retrieval_score"].to_numpy(),
    }
    raw_plan_seconds = float(time.perf_counter() - plan_started)
    group_codes = tuple(
        int(value) for value in pd.factorize(dataset_rows["query_group_id"].astype(str), sort=False)[0].tolist()
    )
    signature_ids = tuple(str(signature_id) for signature_id in raw_plan["signature_ids"])
    plan_signature_ids = frozenset(signature_ids)
    featurizer_started = time.perf_counter()
    dataset_featurizer, signature_id_to_index = _dataset_featurizer(
        context, signature_ids, name_tuples=name_tuples, n_jobs=n_jobs
    )
    request_seeds = context.cluster_seeds_require
    # Share prepared native features and restrict request seeds to this shard.
    featurizer = dataset_featurizer.with_cluster_seeds(
        {signature_id: request_seeds[signature_id] for signature_id in signature_ids if signature_id in request_seeds},
        {
            (left, right)
            for left, right in context.cluster_seeds_disallow
            if left in plan_signature_ids and right in plan_signature_ids
        },
    )
    featurizer_seconds = float(time.perf_counter() - featurizer_started)
    batch, row_signals = _arrow_labeled_plan_to_batch_and_row_signals(
        plan=raw_plan,
        rows=dataset_rows,
        signature_id_to_index=signature_id_to_index,
        row_group_ids=group_codes,
    )
    row_seed_bypass = _arrow_row_seed_bypass_mask(
        dataset_rows,
        cluster_seeds_require=request_seeds,
    )
    pair_row_indices = np.asarray(batch.pair_row_indices, dtype=np.uint32)
    pair_labels, constraint_summary = _resolve_arrow_rust_pair_labels(
        clusterer=clusterer,
        batch=batch,
        featurizer=featurizer,
        n_jobs=n_jobs,
        pair_seed_bypass=row_seed_bypass[pair_row_indices],
    )
    fused_pairwise_started = time.perf_counter()
    fused_pairwise = compute_candidate_batch_pairwise_model_and_aggregate_stats(
        None,
        batch,
        classifier=clusterer.classifier,
        featurizer_info=clusterer.featurizer_info,
        nameless_classifier=clusterer.nameless_classifier,
        nameless_featurizer_info=clusterer.nameless_featurizer_info,
        pair_labels=pair_labels,
        n_jobs=max(1, int(n_jobs)),
        total_ram_bytes=int(total_ram_bytes),
        runtime_context=context.runtime_context,
        featurizer=featurizer,
    )
    fused_pairwise_seconds = float(time.perf_counter() - fused_pairwise_started)
    overlap = sorted(set(row_signals) & set(fused_pairwise.row_signals))
    if overlap:
        raise ValueError(f"raw Arrow row signals overlap fused pairwise signals: {overlap}")
    row_signals.update(fused_pairwise.row_signals)
    _validate_row_signals(row_signals)

    non_pairwise_started = time.perf_counter()
    non_pairwise_features = {
        str(column): np.asarray(values, dtype=np.float32)
        for column, values in build_promoted_non_pairwise_row_features(batch, row_signals).items()
    }
    non_pairwise_seconds = float(time.perf_counter() - non_pairwise_started)
    feature_values = _assemble_promoted_feature_values(
        batch=batch,
        target_features=target_features,
        non_pairwise_features=non_pairwise_features,
        pairwise_stats=fused_pairwise.pairwise_stats,
    )
    vetoed = _constraint_disallow_veto_signal(_constraint_row_signals(batch, pair_labels), row_count)
    if vetoed is not None:
        feature_values[CONSTRAINT_DISALLOW_VETOED_COLUMN] = np.asarray(vetoed, dtype=bool)
    raw_plan_telemetry = dict(raw_plan.get("telemetry", {}) or {})
    summary = {
        "dataset": dataset_name,
        "rows": int(row_count),
        "rust_pairwise_aggregate_pairs": int(batch.pair_count),
        "separate_rust_pairwise_aggregate_pairs": 0,
        "fused_pairwise_pairs": int(batch.pair_count),
        "pair_operation_count": int(batch.pair_count),
        "pairwise_model_pairs": int(batch.pair_count),
        "component_count": int(dataset_rows["candidate_component_key"].astype(str).nunique()),
        "query_group_count": int(dataset_rows["query_group_id"].astype(str).nunique()),
        "component_scope": "block-local",
        "row_component_scope": context.row_component_scope,
        "pairwise_component_scope": context.pairwise_component_scope,
        "full_summary_cache_size": 0,
        "residual_summary_cache_size": 0,
        "retrieval_policy": rust_module.DEFAULT_HYBRID_CENTROID_POLICY_NAME,
        "retrieval_max_block_component_size": int(context.max_block_component_size),
        "specter_embeddings": int(raw_plan_telemetry.get("specter_count", 0) or 0),
        **_feature_nan_policy_summary(),
        **constraint_summary,
        "raw_arrow_labeled_plan_seconds": round(raw_plan_seconds, 3),
        "raw_arrow_featurizer_seconds": round(featurizer_seconds, 3),
        "fused_pairwise_seconds": round(fused_pairwise_seconds, 3),
        "pairwise_model_seconds": round(fused_pairwise_seconds, 3),
        "pairwise_model_featurize_seconds": round(float(fused_pairwise.telemetry["feature_seconds"]), 3),
        "pairwise_model_predict_seconds": round(float(fused_pairwise.telemetry["predict_seconds"]), 3),
        "non_pairwise_formula_seconds": round(non_pairwise_seconds, 3),
        "rust_pairwise_aggregate_seconds": 0.0,
        "raw_arrow_labeled_plan_telemetry": raw_plan_telemetry,
        "seconds": round(float(time.perf_counter() - started), 3),
    }
    del pair_labels, fused_pairwise, featurizer
    return feature_values, summary


def _sample_query_groups_for_smoke(labels: pd.DataFrame, max_query_groups: int) -> pd.DataFrame:
    """Deterministically cap a row table to at most ``max_query_groups`` query groups.

    Preserves both positive-bearing and all-negative query groups when both exist so
    smoke runs exercise ranker fitting with both labels.
    """
    if max_query_groups <= 0:
        raise ValueError("max_query_groups must be > 0")
    if labels.empty:
        return labels
    query_ids = labels["query_group_id"].astype(str)
    unique_qids = sorted(query_ids.unique())
    if len(unique_qids) <= max_query_groups:
        return labels
    if "label" in labels.columns and max_query_groups >= 2:
        has_pos = labels.groupby(query_ids)["label"].max() > 0
        pos_qids = [str(qid) for qid, flag in has_pos.items() if bool(flag)]
        neg_qids = [str(qid) for qid, flag in has_pos.items() if not bool(flag)]
        selected: list[str] = []
        pos_idx = 0
        neg_idx = 0
        while len(selected) < max_query_groups and (pos_idx < len(pos_qids) or neg_idx < len(neg_qids)):
            if pos_idx < len(pos_qids):
                selected.append(pos_qids[pos_idx])
                pos_idx += 1
            if len(selected) < max_query_groups and neg_idx < len(neg_qids):
                selected.append(neg_qids[neg_idx])
                neg_idx += 1
    else:
        selected = unique_qids[:max_query_groups]
    selected_set = set(selected)
    return labels.loc[query_ids.isin(selected_set)].reset_index(drop=True)


def _validate_frozen_task_bindings(
    manifest: Mapping[str, Any],
    roles: BlockRoles,
    *,
    task_role: str | None = None,
    index_sha256: str | None = None,
    task_binding: Mapping[str, Any] | None = None,
    manifest_dir: Path = Path("."),
) -> None:
    """Check the roles and block provenance of every frozen task table."""
    tables = manifest["tables"]
    if roles.projected:
        if tables.keys() != {"fit_pool"} or task_role not in (None, "fit_pool"):
            raise ValueError("Projected roles require a single fit_pool task table")
        require_fit_pool_coverage(roles, tables["fit_pool"]["blocks"])
        return
    roles.require_current_exclusions()
    roles.require_assignment(manifest, context="Frozen linker tasks")
    bound_blocks = set()
    if task_role is not None:
        if task_role not in tables:
            raise ValueError(f"Missing frozen linker table for {task_role!r}")
        tables = {task_role: tables[task_role]}
    for role, table in tables.items():
        blocks = set(table["blocks"])
        assigned = {block for block, assignment in roles.block_to_role.items() if assignment == role}
        if not blocks or blocks != assigned:
            raise ValueError(
                f"Linker task {role!r} does not match the frozen block roles. "
                f"Missing {sorted(assigned - blocks)}. Unexpected {sorted(blocks - assigned)}."
            )
        bound_blocks.update(blocks)
    if roles.evidence_sha256 is None:
        raise ValueError("Frozen linker tasks require ledger-backed roles")
    bindings = manifest.get(BLOCK_BINDINGS_FIELD)
    if task_role is not None and isinstance(bindings, dict):
        bindings = {block: bindings.get(block) for block in bound_blocks}
    roles.require_bindings({BLOCK_BINDINGS_FIELD: bindings}, bound_blocks, context="Frozen linker tasks")
    common = require_linker_input_binding(roles, manifest.get("linker_input_binding"), index_sha256=index_sha256)
    if task_binding is not None:
        common.update(task_binding)
    for table in tables.values():
        for block, spec in table["blocks"].items():
            path = spec.get("input_manifest")
            if not isinstance(path, str) or not path:
                raise ValueError(f"Incomplete frozen linker input receipt for {block!r}. Rebuild frozen linker tasks.")
            require_linker_input_receipt(
                roles,
                block,
                read_json_object(manifest_dir / path),
                common,
                {manifest_dir / spec["seeds"]: spec["seeds_sha256"]},
            )


def _materialize_frozen_linker_tasks(
    manifest_path: Path,
    roles: BlockRoles,
    *,
    target_features: Sequence[str],
    name_tuples: frozenset[tuple[str, str]],
    clusterer: Clusterer,
    pairwise_bundle_binding_digest: str,
    n_jobs: int,
    total_ram_bytes: int,
    max_query_groups: int | None,
) -> tuple[pd.DataFrame, list[dict[str, Any]], str, str]:
    """Verify frozen fit-pool tasks and attach features to the original windows."""
    role = "fit_pool"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict):
        raise ValueError(f"Expected a task manifest object: {manifest_path}")
    index_sha256 = clusterer.feature_contract[NAME_COUNTS_MANIFEST_SHA256_FIELD]
    task_binding = require_linker_task_binding(
        manifest, index_sha256=index_sha256, pairwise_bundle_binding_digest=pairwise_bundle_binding_digest
    )
    if task_binding["use_default_constraints_as_supervision"] is not clusterer.use_default_constraints_as_supervision:
        raise ValueError("Frozen linker tasks use different use_default_constraints_as_supervision")
    if manifest["retrieval_top_k"] != DEFAULT_RETRIEVAL_TOP_K:
        raise ValueError("Frozen linker tasks require top-25 windows")
    _validate_frozen_task_bindings(
        manifest,
        roles,
        task_role=role,
        index_sha256=index_sha256,
        task_binding=task_binding,
        manifest_dir=manifest_path.parent,
    )
    summaries = []
    table = manifest["tables"][role]
    table_path = manifest_path.parent / table["path"]
    content_digest = fit_pool_task_content_digest(manifest, manifest_dir=manifest_path.parent)
    rows = pd.read_parquet(table_path)
    expected_counts = {
        block: spec["counts"]["rows"] for block, spec in table["blocks"].items() if spec["counts"]["rows"]
    }
    if rows["dataset"].value_counts().to_dict() != expected_counts:
        raise ValueError(f"Frozen linker rows do not match block counts: {table_path}")
    if max_query_groups is not None:
        rows = _sample_query_groups_for_smoke(rows, max_query_groups)
    materialized = []
    blocks = table["blocks"]
    blocks_with_rows = rows.groupby("dataset", sort=False)
    for block in (*blocks_with_rows.indices, *sorted(blocks.keys() - blocks_with_rows.indices.keys())):
        spec = blocks[block]
        seeds = read_frozen_seeds(spec, manifest_dir=manifest_path.parent)
        with ArrowDataset.open(
            manifest_path.parent / spec["arrow_dir"], require_specter=True, require_name_counts_index=True
        ) as arrow:
            if arrow.generation_id != spec["arrow_generation_id"]:
                raise ValueError(f"Frozen linker Arrow generation changed for {block!r}")
            require_arrow_name_counts_index_for_clusterer(clusterer, arrow, context=f"frozen linker task {block!r}")
            if block not in blocks_with_rows.indices:
                continue
            block_rows = rows.iloc[blocks_with_rows.indices[block]]
            members = members_by_component(seeds)
            context = ArrowRustDatasetContext(
                dataset_name=str(block),
                row_component_scope="block-local",
                pairwise_component_scope="block-local",
                runtime_context=build_runtime_context("joint_safe_link_arrow_rust_featureization"),
                arrow_dataset=arrow,
                component_members=members,
                cluster_seeds_require=seeds,
                cluster_seeds_disallow=frozenset(),
                max_block_component_size=max(map(len, members.values())),
                shard_query_signature_ids=frozenset(block_rows["query_signature_id"]),
            )
            try:
                group_codes = pd.factorize(block_rows["query_group_id"], sort=False)[0]
                for _, shard in block_rows.groupby(group_codes // 128, sort=False):
                    features, summary = _materialize_arrow_rust_dataset_rows(
                        context=context,
                        rows=shard,
                        target_features=target_features,
                        name_tuples=name_tuples,
                        clusterer=clusterer,
                        n_jobs=n_jobs,
                        total_ram_bytes=total_ram_bytes,
                        max_exemplars=PRODUCTION_MAX_EXEMPLARS,
                    )
                    feature_rows = _rows_with_materialized_target_features(shard, features, target_features)
                    _validate_materialized_target_features(feature_rows, target_features, context=f"{role}: {block}")
                    materialized.append(feature_rows)
                    summaries.append({"table_key": role, **summary})
            finally:
                _release_arrow_rust_dataset_context(context)
    if not materialized:
        raise ValueError(f"No fit_pool candidate rows in {table_path}")
    return (
        pd.concat(materialized, ignore_index=True),
        summaries,
        hashlib.sha256(manifest_bytes).hexdigest(),
        content_digest,
    )


PROVISIONAL_CUTOFFS_MARKER = "PROVISIONAL_CUTOFFS_DO_NOT_SHIP.json"


def _tuning_metadata(target: Mapping[str, Any]) -> Mapping[str, Any]:
    metadata = target.get("tuning_metadata")
    return metadata if isinstance(metadata, Mapping) else {}


def _target_requires_cutoff_recalibration(target: Mapping[str, Any]) -> bool:
    return target.get("status") == CANDIDATE_RECALIBRATION_STATUS or bool(
        _tuning_metadata(target).get("cutoffs_recalibration_required")
    )


def _matches_published_tuned_bundle(
    source_bundle_dir: Path | None,
    *,
    target: Mapping[str, Any],
    gate_cutoffs: Sequence[float],
) -> bool:
    """Return True when ``source_bundle_dir`` is a published bundle bound to ``target`` and ``gate_cutoffs``."""
    if source_bundle_dir is None:
        return False
    if (source_bundle_dir / PROVISIONAL_CUTOFFS_MARKER).exists() or (
        source_bundle_dir / "SMOKE_MODE_DO_NOT_SHIP.json"
    ).exists():
        return False
    manifest_path = source_bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = read_json_object(manifest_path)
    metadata_relpath = COMPLETE_MANIFEST_FILES["incremental_linker_metadata"]
    if metadata_relpath not in manifest.get("sha256", {}):
        return False
    metadata = read_json_object(source_bundle_dir / metadata_relpath)
    return metadata.get("target_spec_digest") == canonical_json_digest(dict(target)) and metadata.get(
        "gate_config"
    ) == cutoff_gate_config(float(gate_cutoffs[0]), float(gate_cutoffs[1]))


def _validate_cutoff_calibration_binding(
    target: Mapping[str, Any],
    *,
    gate_cutoffs: Sequence[float],
    calibration_path: Path | None,
    pairwise_bundle_binding_digest: str,
    fit_pool_task_content_sha256: str,
    allow_provisional_cutoffs: bool = False,
    source_bundle_dir: Path | None = None,
) -> tuple[dict[str, Any] | None, str, bool]:
    """Check that gate cutoffs were calibrated for this exact ranker recipe.

    A tuned candidate target changes the score scale, so the archived cutoffs no longer apply.
    It needs a calibration receipt whose ``params_digest`` matches the resolved recipe.

    Args:
        target: Promoted-linker target, possibly written by ``--tune-ranker``.
        gate_cutoffs: ``(t_full, t_init)`` from the command line.
        calibration_path: Calibration receipt JSON, if any.
        pairwise_bundle_binding_digest: Digest of the pairwise bundle the ranker reads.
        fit_pool_task_content_sha256: Fit-pool content digest, shared by the private and projected task layouts.
        allow_provisional_cutoffs: Build a judging-only bundle without a receipt.

    Returns:
        ``(calibration_payload, expected_params_digest, is_provisional_bundle)``.

    Raises:
        ValueError: If the receipt is missing, provisional, stale, or disagrees with the cutoffs.
    """
    tuning_meta = _tuning_metadata(target)
    expected_digest = canonical_linker_params_digest(
        target["params"],
        features=target["features"],
        retrieval_top_k=DEFAULT_RETRIEVAL_TOP_K,
        random_state=int(tuning_meta.get("primary_seed", 13)),
        pairwise_bundle_binding_digest=pairwise_bundle_binding_digest,
        fit_pool_task_content_sha256=fit_pool_task_content_sha256,
    )
    recorded_digest = tuning_meta.get("params_digest")
    if recorded_digest is not None and recorded_digest != expected_digest:
        raise ValueError(
            "Target tuning_metadata.params_digest does not match resolved params/features/inputs: "
            f"recorded={recorded_digest} expected={expected_digest}"
        )
    if allow_provisional_cutoffs and calibration_path is not None:
        raise ValueError("Do not combine --allow-provisional-cutoffs with --cutoff-calibration-json")
    if calibration_path is None:
        if (
            _target_requires_cutoff_recalibration(target)
            and not allow_provisional_cutoffs
            and not _matches_published_tuned_bundle(source_bundle_dir, target=target, gate_cutoffs=gate_cutoffs)
        ):
            raise ValueError(
                "Tuned linker candidate target requires calibrated cutoffs via --cutoff-calibration-json "
                "before finalizing a production bundle (or pass --allow-provisional-cutoffs to build a "
                f"non-publishable bundle marked {PROVISIONAL_CUTOFFS_MARKER} for judging)"
            )
        return None, expected_digest, allow_provisional_cutoffs

    payload = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"--cutoff-calibration-json must contain a JSON object: {calibration_path}")
    if payload.get("status") != "calibrated":
        raise ValueError(
            f"--cutoff-calibration-json must have status='calibrated' (got {payload.get('status')!r}); "
            "provisional tuning cutoffs cannot finalize a production bundle"
        )
    for key, supplied in (("t_full", float(gate_cutoffs[0])), ("t_init", float(gate_cutoffs[1]))):
        value = payload.get(key)
        if isinstance(value, bool) or not isinstance(value, int | float) or not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"--cutoff-calibration-json {key} must be a probability in [0, 1], got {value!r}")
        if float(value) != supplied:
            raise ValueError(
                f"--gate-cutoffs {key}={supplied!r} does not match --cutoff-calibration-json {key}={value!r}"
            )
    if payload.get("params_digest") != expected_digest:
        raise ValueError(
            "--cutoff-calibration-json params_digest mismatch: "
            f"calibration={payload.get('params_digest')!r} expected={expected_digest!r}"
        )
    for key, expected in (
        ("pairwise_bundle_binding_digest", pairwise_bundle_binding_digest),
        ("fit_pool_task_content_sha256", fit_pool_task_content_sha256),
    ):
        if payload.get(key) is not None and payload[key] != expected:
            raise ValueError(
                f"--cutoff-calibration-json {key} mismatch: calibration={payload[key]!r} expected={expected!r}"
            )
    return payload, expected_digest, False


def _validate_tune_arguments(args: argparse.Namespace) -> None:
    """Reject flags that would make a tuning run look like a publishable finalize run."""
    if args.gate_cutoffs is not None:
        raise ValueError("--tune-ranker does not publish a bundle; omit --gate-cutoffs")
    if args.cutoff_calibration_json is not None:
        raise ValueError("--tune-ranker cannot be combined with --cutoff-calibration-json")
    if args.allow_provisional_cutoffs:
        raise ValueError("--tune-ranker cannot be combined with --allow-provisional-cutoffs")
    if args.max_query_groups_per_table is not None:
        raise ValueError("--tune-ranker cannot be combined with --max-query-groups-per-table smoke mode")
    cutoffs = tuple(float(value) for value in args.tune_archived_cutoffs)
    if len(cutoffs) != 2 or any(not 0.0 <= value <= 1.0 for value in cutoffs):
        raise ValueError(f"--tune-archived-cutoffs must be two probabilities in [0, 1], got {cutoffs!r}")


def _run_tune_ranker(
    args: argparse.Namespace,
    *,
    output_dir: Path,
    target: Mapping[str, Any],
    rows: pd.DataFrame,
    featureization_summaries: list[dict[str, Any]],
    pairwise_binding: Mapping[str, Any],
    binding_digest: str,
    task_digest: str,
    content_digest: str,
    roles_sha256: str,
) -> dict[str, Any]:
    """Search linker recipes on the fit pool and write a candidate target with provisional cutoffs."""
    archived = tuple(float(value) for value in args.tune_archived_cutoffs)
    candidate_target, tuning_report, provisional_cutoffs = tune_linker_ranker(
        rows,
        feature_columns=target["features"],
        incumbent_params=target["params"],
        archived_cutoffs=(archived[0], archived[1]),
        n_iter=args.tune_n_iter,
        max_trees=args.tune_max_trees,
        confirm_seeds=tuple(args.tune_confirm_seeds),
        confirm_top_k=args.tune_confirm_top_k,
        search_seed=args.tune_search_seed,
        n_jobs=args.n_jobs,
        pairwise_bundle_binding_digest=binding_digest,
        fit_pool_task_content_sha256=content_digest,
        incumbent_variant=str(target.get("variant", "incumbent")),
        incumbent_requires_recalibration=_target_requires_cutoff_recalibration(target),
        incumbent_primary_seed=int(_tuning_metadata(target).get("primary_seed", 13)),
    )
    output_dir.mkdir(parents=True)
    candidate_target_path = output_dir / "candidate_target.json"
    provisional_cutoffs_path = output_dir / "provisional_cutoffs.json"
    _write_json(candidate_target_path, candidate_target)
    _write_json(provisional_cutoffs_path, provisional_cutoffs)
    report = {
        "mode": "tune-ranker",
        "candidate_target_path": str(candidate_target_path),
        "provisional_cutoffs_path": str(provisional_cutoffs_path),
        "incumbent_target_json": str(args.target_json.resolve()),
        "pairwise_bundle_binding": dict(pairwise_binding),
        "pairwise_bundle_binding_digest": binding_digest,
        "block_role_assignments_sha256": roles_sha256,
        "linker_task_manifest_sha256": task_digest,
        "fit_pool_task_content_sha256": content_digest,
        "feature_materialization_summaries": featureization_summaries,
        "feature_nan_policy": _feature_nan_policy_summary(),
        **tuning_report,
    }
    _write_json(output_dir / "linker_tuning_report.json", report)
    return report


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Fit and publish a complete model with its task-to-ranker provenance."""
    output_dir = args.output_dir.resolve()
    pairwise_path = args.pairwise_model_path.resolve()
    if output_dir.exists():
        raise SystemExit(f"--output-dir must name a new directory: {output_dir}")
    if output_dir.is_relative_to(pairwise_path):
        raise SystemExit("--output-dir must be outside --pairwise-model-path")
    smoke_limit = args.max_query_groups_per_table
    complete_model_dir = output_dir / ("smoke_model_DO_NOT_SHIP" if smoke_limit is not None else pairwise_path.name)
    if args.tune_ranker:
        _validate_tune_arguments(args)
        gate_config = None
    elif args.gate_cutoffs is None:
        raise ValueError("--gate-cutoffs is required when finalizing a linker bundle")
    else:
        gate_config = cutoff_gate_config(*args.gate_cutoffs)
    target = _load_target(args.target_json)
    authority = load_packaged_artifact_authority(name_counts_index_root=args.name_counts_index_root)
    roles = load_block_roles(args.block_role_assignments, allow_fit_pool_projection=True)
    pairwise_binding = pairwise_bundle_binding(pairwise_path, expected_artifact_hashes=authority.hashes)
    binding_digest = canonical_json_digest(pairwise_binding)
    calibration_receipt: dict[str, Any] | None = None
    params_digest: str | None = None
    provisional = False
    early_content_digest: str | None = None
    if gate_config is not None:
        # Check the cutoff receipt before the expensive featurization.
        early_content_digest = fit_pool_task_content_digest(
            read_json_object(args.linker_task_manifest), manifest_dir=args.linker_task_manifest.parent
        )
        calibration_receipt, params_digest, provisional = _validate_cutoff_calibration_binding(
            target,
            gate_cutoffs=args.gate_cutoffs,
            calibration_path=args.cutoff_calibration_json,
            pairwise_bundle_binding_digest=binding_digest,
            fit_pool_task_content_sha256=early_content_digest,
            allow_provisional_cutoffs=args.allow_provisional_cutoffs,
            source_bundle_dir=pairwise_path,
        )
    clusterer = load_clusterer(pairwise_path, n_jobs=args.n_jobs, expected_artifact_hashes=authority.hashes)
    started = time.perf_counter()
    rows, featureization_summaries, task_digest, content_digest = _materialize_frozen_linker_tasks(
        args.linker_task_manifest,
        roles,
        target_features=target["features"],
        name_tuples=authority.name_tuples.pairs,
        clusterer=clusterer,
        pairwise_bundle_binding_digest=binding_digest,
        n_jobs=args.n_jobs,
        total_ram_bytes=args.total_ram_bytes,
        max_query_groups=smoke_limit,
    )
    if early_content_digest is not None and content_digest != early_content_digest:
        raise ValueError("Frozen linker task manifest or fit_pool content changed during materialization")
    if gate_config is None:
        return _run_tune_ranker(
            args,
            output_dir=output_dir,
            target=target,
            rows=rows,
            featureization_summaries=featureization_summaries,
            pairwise_binding=pairwise_binding,
            binding_digest=binding_digest,
            task_digest=task_digest,
            content_digest=content_digest,
            roles_sha256=roles.sha256,
        )
    calibrated = fit_linker(
        {
            "feature_columns": target["features"],
            "best_params": target["params"],
            "random_state": int(_tuning_metadata(target).get("primary_seed", 13)),
        },
        fit_pool_rows=rows,
        gate_config=gate_config,
        n_jobs=args.n_jobs,
    )

    output_dir.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix=".linker-release-", dir=output_dir) as work_dir:
        artifact_dir = Path(work_dir) / LINKER_STAGING_DIRNAME
        artifact_metadata = save_incremental_linking_artifact(
            calibrated.model,
            artifact_dir,
            retrieval_top_k=calibrated.retrieval_top_k,
            gate_config=calibrated.gate_config,
            target_spec=target,
            pairwise_bundle_binding=pairwise_binding,
            fit_pool_task_content_sha256=content_digest,
        )
        extra_markers: dict[str, dict[str, Any]] = {}
        if smoke_limit is not None:
            extra_markers["SMOKE_MODE_DO_NOT_SHIP.json"] = {
                "smoke_mode": True,
                "max_query_groups_per_table": smoke_limit,
            }
        if provisional:
            # Release packaging refuses this marker until apply_reviewed_eps.py stamps reviewed cutoffs.
            extra_markers[PROVISIONAL_CUTOFFS_MARKER] = {
                "provisional_cutoffs": True,
                "params_digest": params_digest,
                "booster_sha256": artifact_metadata["booster_sha256"],
                "t_full": float(args.gate_cutoffs[0]),
                "t_init": float(args.gate_cutoffs[1]),
            }
        finalized = finalize_production_bundle(
            pairwise_bundle_dir=pairwise_path,
            output_bundle_dir=complete_model_dir,
            incremental_linker_artifact_dir=artifact_dir,
            target_json=args.target_json,
            expected_artifact_hashes=authority.hashes,
            extra_markers=extra_markers or None,
        )
    complete_model = load_production_model(complete_model_dir, expected_artifact_hashes=authority.hashes)
    if complete_model.incremental_linker_artifact is None:
        raise RuntimeError("Reloaded complete model does not contain an incremental linker artifact")

    result = {
        "mode": "arrow-rust",
        "complete_model_path": str(complete_model_dir),
        "model_manifest_path": str(finalized.manifest_path),
        "target_json": str(args.target_json.resolve()),
        "feature_count": target["feature_count"],
        "n_estimators": target["params"]["n_estimators"],
        "model_params": target["params"],
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "block_role_assignments_sha256": roles.sha256,
        "linker_task_manifest_sha256": task_digest,
        "fit_pool_task_content_sha256": content_digest,
        "ranker_booster_sha256": artifact_metadata["booster_sha256"],
        "pairwise_bundle_binding_digest": binding_digest,
        "use_default_constraints_as_supervision": clusterer.use_default_constraints_as_supervision,
        "target_spec_digest": artifact_metadata["target_spec_digest"],
        "pairwise_bundle_binding": pairwise_binding,
        "input_artifact_hashes": authority.hashes,
        "feature_materialization_summaries": {"training": featureization_summaries},
        "feature_nan_policy": _feature_nan_policy_summary(),
        "artifact_summary": dict(artifact_metadata),
        "training_summary": calibrated.training_summary,
        "abstain_rule": calibrated.abstain_rule_summary,
        "component_scope": "block-local",
        "smoke_mode": smoke_limit is not None,
        "max_query_groups_per_table": smoke_limit,
        "provisional_cutoffs": provisional,
    }
    if calibration_receipt is not None:
        result["cutoff_calibration_binding"] = calibration_receipt
    _write_json(output_dir / "linker_training_report.json", result)
    return result


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return parsed


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--gate-cutoffs",
        nargs=2,
        metavar=("T_FULL", "T_INIT"),
        type=float,
        default=None,
        help="Link above these ranker probabilities for full-name and initial-only queries (omit with --tune-ranker).",
    )
    parser.add_argument(
        "--cutoff-calibration-json",
        type=Path,
        default=None,
        help="Calibration receipt binding --gate-cutoffs to a tuned target's params_digest.",
    )
    parser.add_argument(
        "--allow-provisional-cutoffs",
        action="store_true",
        help=f"Build a judging-only bundle marked {PROVISIONAL_CUTOFFS_MARKER}; release packaging rejects it.",
    )
    parser.add_argument(
        "--tune-ranker",
        action="store_true",
        help=(
            "Search linker recipes on the frozen fit pool. Writes candidate_target.json, "
            "provisional_cutoffs.json, and linker_tuning_report.json; never builds a bundle."
        ),
    )
    parser.add_argument("--tune-n-iter", type=_positive_int, default=40, help="TPE trials for --tune-ranker.")
    parser.add_argument("--tune-max-trees", type=_positive_int, default=DEFAULT_LINKER_MAX_TREES)
    parser.add_argument("--tune-confirm-top-k", type=_positive_int, default=6)
    parser.add_argument("--tune-search-seed", type=int, default=42)
    parser.add_argument("--tune-confirm-seeds", nargs="+", type=int, default=list(DEFAULT_LINKER_CONFIRM_SEEDS))
    parser.add_argument(
        "--tune-archived-cutoffs",
        nargs=2,
        metavar=("T_FULL", "T_INIT"),
        type=float,
        default=list(DEFAULT_LINKER_ARCHIVED_CUTOFFS),
        help="Incumbent cutoffs that anchor link-rate matching during --tune-ranker.",
    )
    parser.add_argument("--linker-task-manifest", type=Path, required=True, help="Manifest for frozen fit_pool tasks.")
    parser.add_argument("--block-role-assignments", type=Path, required=True, help="Roles used to build the tasks.")
    parser.add_argument("--target-json", type=Path, required=True, help="Explicit promoted-linker target JSON.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--pairwise-model-path",
        type=Path,
        required=True,
        help="Calibrated pairwise-only or complete model bundle.",
    )
    parser.add_argument(
        "--name-counts-index-root",
        type=Path,
        required=True,
        help="Use the index bound to the training Arrow manifests.",
    )
    # Require an explicit allocation; a fixed default can exceed the shared CPU budget.
    parser.add_argument("--n-jobs", type=_positive_int, required=True)
    parser.add_argument("--total-ram-bytes", type=_positive_int, default=DEFAULT_TOTAL_RAM_BYTES)
    parser.add_argument(
        "--max-query-groups-per-table",
        type=_positive_int,
        default=None,
        help="Small-sample smoke mode: cap the fit_pool table at N query groups.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    _add_common_arguments(parser)
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run(args)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
