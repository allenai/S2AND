"""Fit a linker on frozen tasks and finalize a calibrated production bundle."""

from __future__ import annotations

import argparse
import gc
import json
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
    compute_candidate_batch_pairwise_model_and_aggregate_stats,
)
from s2and.incremental_linking_training.data_loading import load_clusterer  # noqa: E402
from s2and.incremental_linking_training.fit import fit_linker  # noqa: E402
from s2and.incremental_linking_training.gate import cutoff_gate_config  # noqa: E402
from s2and.incremental_linking_training.ranker import PROMOTED_PAIRWISE_COLUMNS, _classic_feature_matrix  # noqa: E402
from s2and.model import Clusterer  # noqa: E402
from s2and.model_pairwise import lightgbm_booster  # noqa: E402
from s2and.production_bundle import finalize_production_bundle  # noqa: E402
from s2and.production_bundle_contract import COMPLETE_MANIFEST_FILES  # noqa: E402
from s2and.production_model import pairwise_bundle_binding  # noqa: E402
from s2and.production_training_contract import load_packaged_artifact_authority  # noqa: E402
from s2and.runtime import build_runtime_context  # noqa: E402
from s2and.rust_calls import get_constraint_labels_index_arrays_rust  # noqa: E402
from scripts.common.arrow_roots import read_json_object  # noqa: E402
from scripts.common.block_roles import BlockRoles, load_block_roles  # noqa: E402
from scripts.common.linker_seeds import (  # noqa: E402
    PRODUCTION_MAX_EXEMPLARS,
    members_by_component,
    read_frozen_seeds,
)
from scripts.common.stage0_invariants import (  # noqa: E402
    PROVISIONAL_CUTOFFS_MARKER,
    fit_pool_table,
    fit_pool_task_content_digest,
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


def _load_target(path: Path) -> dict[str, Any]:
    """Read a linker target and check it before the expensive featurization."""
    target = read_json_object(path)
    if tuple(target["features"]) != promoted_linker_feature_columns():
        raise ValueError(
            "Promoted target features must exactly match promoted_linker_feature_columns() "
            f"in canonical order in {path}"
        )
    n_estimators = target["params"].get("n_estimators")
    if isinstance(n_estimators, bool) or not isinstance(n_estimators, int) or n_estimators <= 0:
        raise ValueError(f"Promoted target params.n_estimators must be a positive integer in {path}")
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


def _read_task_manifest(manifest_path: Path) -> tuple[dict[str, Any], str]:
    """Read the frozen task manifest and return it with its fit-pool content digest."""
    manifest = read_json_object(manifest_path)
    return manifest, fit_pool_task_content_digest(manifest, manifest_dir=manifest_path.parent)


def _materialize_frozen_linker_tasks(
    manifest: Mapping[str, Any],
    roles: BlockRoles,
    *,
    manifest_dir: Path,
    target_features: Sequence[str],
    name_tuples: frozenset[tuple[str, str]],
    clusterer: Clusterer,
    pairwise_bundle_binding_digest: str,
    n_jobs: int,
    total_ram_bytes: int,
    max_query_groups: int | None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Verify frozen fit-pool tasks and attach features to the original windows."""
    role = "fit_pool"
    index_sha256 = clusterer.feature_contract[NAME_COUNTS_MANIFEST_SHA256_FIELD]
    task_binding = require_linker_task_binding(
        manifest, index_sha256=index_sha256, pairwise_bundle_binding_digest=pairwise_bundle_binding_digest
    )
    if task_binding["use_default_constraints_as_supervision"] is not clusterer.use_default_constraints_as_supervision:
        raise ValueError("Frozen linker tasks use different use_default_constraints_as_supervision")
    if manifest["retrieval_top_k"] != DEFAULT_RETRIEVAL_TOP_K:
        raise ValueError("Frozen linker tasks require top-25 windows")
    table = fit_pool_table(manifest, roles)
    summaries = []
    table_path = manifest_dir / table["path"]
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
        seeds = read_frozen_seeds(spec, manifest_dir=manifest_dir)
        with ArrowDataset.open(
            manifest_dir / spec["arrow_dir"], require_specter=True, require_name_counts_index=True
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
    return pd.concat(materialized, ignore_index=True), summaries


def _tuning_metadata(target: Mapping[str, Any]) -> Mapping[str, Any]:
    metadata = target.get("tuning_metadata")
    return metadata if isinstance(metadata, Mapping) else {}


def _out_of_fold_summary(scored: pd.DataFrame, *, t_full: float, t_init: float) -> dict[str, Any]:
    """Summarize out-of-fold ranker probabilities on Gold-labeled candidates.

    Args:
        scored: One row per candidate with ``fold``, ``query_group_id``, ``initial_only``, ``label`` and
            ``probability``.
        t_full: Full-name cutoff; a query links when its top probability is above it.
        t_init: Initial-only cutoff.

    Returns:
        Row AUC, and per query view the top-1 accuracy and the link rate, precision and recall at the cutoffs.
    """
    from sklearn.metrics import roc_auc_score

    def auc(frame: pd.DataFrame) -> float | None:
        return float(roc_auc_score(frame["label"], frame["probability"])) if frame["label"].nunique() == 2 else None

    top = (
        scored.sort_values(["query_group_id", "probability"], ascending=[True, False], kind="stable")
        .groupby("query_group_id", sort=False)
        .head(1)
    )
    top = top.assign(
        has_positive=top["query_group_id"].map(scored.groupby("query_group_id")["label"].max()).eq(1),
        # The gate rounds a tie toward abstention.
        linked=top["probability"].to_numpy() > np.where(top["initial_only"], t_init, t_full),
    )

    def view(frame: pd.DataFrame) -> dict[str, Any]:
        positives = int(frame["has_positive"].sum())
        linked = frame.loc[frame["linked"], "label"]
        return {
            "queries": len(frame),
            "queries_with_positive": positives,
            "top1_accuracy_given_positive": float(frame.loc[frame["has_positive"], "label"].mean())
            if positives
            else None,
            "link_rate": float(frame["linked"].mean()) if len(frame) else None,
            "link_precision": float(linked.mean()) if len(linked) else None,
            "recall_of_linkable": float(linked.sum() / positives) if positives else None,
        }

    return {
        "rows": len(scored),
        "positive_rows": int(scored["label"].sum()),
        "row_auc": auc(scored),
        "per_fold_row_auc": [auc(frame) for _, frame in scored.groupby("fold", sort=True)],
        "t_full": t_full,
        "t_init": t_init,
        "pooled": view(top),
        "full": view(top[~top["initial_only"]]),
        "initial_only": view(top[top["initial_only"]]),
    }


def _out_of_fold_report(
    rows: pd.DataFrame,
    spec: Mapping[str, Any],
    gate_config: dict[str, Any],
    *,
    folds: int,
    n_jobs: int,
) -> dict[str, Any]:
    """Score each block's Gold-labeled candidates with a ranker fit on the other folds' blocks."""
    blocks = np.random.default_rng(int(spec["random_state"])).permutation(sorted(rows["dataset"].astype(str).unique()))
    if len(blocks) < folds:
        raise ValueError(f"--oof-folds {folds} needs at least {folds} blocks with candidate rows, got {len(blocks)}")
    fold = rows["dataset"].astype(str).map({block: index % folds for index, block in enumerate(blocks)}).to_numpy()
    labeled = rows["candidate_gold_scored"].astype(bool).to_numpy()
    scored = []
    for k in range(folds):
        fitted = fit_linker(dict(spec), fit_pool_rows=rows.loc[fold != k], gate_config=gate_config, n_jobs=n_jobs)
        booster = lightgbm_booster(fitted.model)
        test = rows.loc[(fold == k) & labeled]
        matrix = _classic_feature_matrix(test, tuple(spec["feature_columns"])).to_numpy(dtype=np.float32)
        scored.append(
            pd.DataFrame(
                {
                    "fold": k,
                    "query_group_id": test["query_group_id"].astype(str).to_numpy(),
                    "initial_only": test["query_view"].astype(str).eq("initial_only").to_numpy(),
                    "label": pd.to_numeric(test["label"], errors="coerce").fillna(0).astype(int).to_numpy(),
                    "probability": np.asarray(booster.predict(matrix, num_threads=n_jobs), dtype=np.float64),
                }
            )
        )
    summary = _out_of_fold_summary(
        pd.concat(scored, ignore_index=True),
        t_full=float(gate_config["training_summary"]["t_full"]),
        t_init=float(gate_config["training_summary"]["t_init"]),
    )
    return {"folds": folds, "blocks": len(blocks), "candidates": "gold_scored", **summary}


def _matches_published_bundle(
    source_bundle_dir: Path,
    *,
    target: Mapping[str, Any],
    gate_config: Mapping[str, Any],
    fit_pool_digest: str,
) -> bool:
    """Reuse a complete model's reviewed cutoffs only for the same target and frozen training data."""
    if (source_bundle_dir / PROVISIONAL_CUTOFFS_MARKER).exists() or (
        source_bundle_dir / "SMOKE_MODE_DO_NOT_SHIP.json"
    ).exists():
        return False
    manifest_path = source_bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    metadata_relpath = COMPLETE_MANIFEST_FILES["incremental_linker_metadata"]
    if metadata_relpath not in read_json_object(manifest_path).get("sha256", {}):
        return False
    metadata = read_json_object(source_bundle_dir / metadata_relpath)
    return (
        metadata.get("target_spec_digest") == canonical_json_digest(dict(target))
        and metadata.get("gate_config") == gate_config
        and metadata.get("fit_pool_task_content_sha256") == fit_pool_digest
    )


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
    gate_config = cutoff_gate_config(*args.gate_cutoffs)
    target = _load_target(args.target_json)
    authority = load_packaged_artifact_authority(name_counts_index_root=args.name_counts_index_root)
    roles = load_block_roles(args.block_role_assignments, allow_fit_pool_projection=True)
    pairwise_binding = pairwise_bundle_binding(pairwise_path, expected_artifact_hashes=authority.hashes)
    binding_digest = canonical_json_digest(pairwise_binding)
    manifest, content_digest = _read_task_manifest(args.linker_task_manifest)
    provisional = not _matches_published_bundle(
        pairwise_path, target=target, gate_config=gate_config, fit_pool_digest=content_digest
    )
    clusterer = load_clusterer(pairwise_path, n_jobs=args.n_jobs, expected_artifact_hashes=authority.hashes)
    started = time.perf_counter()
    rows, featureization_summaries = _materialize_frozen_linker_tasks(
        manifest,
        roles,
        manifest_dir=args.linker_task_manifest.parent,
        target_features=target["features"],
        name_tuples=authority.name_tuples.pairs,
        clusterer=clusterer,
        pairwise_bundle_binding_digest=binding_digest,
        n_jobs=args.n_jobs,
        total_ram_bytes=args.total_ram_bytes,
        max_query_groups=smoke_limit,
    )
    spec = {
        "feature_columns": target["features"],
        "best_params": target["params"],
        "random_state": int(_tuning_metadata(target).get("primary_seed", 13)),
    }
    calibrated = fit_linker(spec, fit_pool_rows=rows, gate_config=gate_config, n_jobs=args.n_jobs)
    out_of_fold = (
        _out_of_fold_report(rows, spec, gate_config, folds=args.oof_folds, n_jobs=args.n_jobs)
        if args.oof_folds
        else None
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
            # A smoke fit samples the pool, so it must not claim the full pool's digest.
            # Without it, a smoke model fails release validation even if its marker is deleted.
            fit_pool_task_content_sha256=None if smoke_limit is not None else content_digest,
        )
        extra_markers: dict[str, dict[str, Any]] = {}
        if smoke_limit is not None:
            extra_markers["SMOKE_MODE_DO_NOT_SHIP.json"] = {
                "smoke_mode": True,
                "max_query_groups_per_table": smoke_limit,
            }
        if provisional:
            # Release packaging refuses this marker until apply_reviewed_eps.py stamps reviewed cutoffs.
            extra_markers[PROVISIONAL_CUTOFFS_MARKER] = {"provisional_cutoffs": True}
        finalized = finalize_production_bundle(
            pairwise_bundle_dir=pairwise_path,
            output_bundle_dir=complete_model_dir,
            incremental_linker_artifact_dir=artifact_dir,
            target_json=args.target_json,
            expected_artifact_hashes=authority.hashes,
            extra_markers=extra_markers or None,
        )

    result = {
        "mode": "arrow-rust",
        "complete_model_path": str(complete_model_dir),
        "model_manifest_path": str(finalized.manifest_path),
        "target_json": str(args.target_json.resolve()),
        "feature_count": len(target["features"]),
        "n_estimators": target["params"]["n_estimators"],
        "model_params": target["params"],
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "use_default_constraints_as_supervision": clusterer.use_default_constraints_as_supervision,
        "feature_materialization_summaries": {"training": featureization_summaries},
        "feature_nan_policy": _feature_nan_policy_summary(),
        "artifact_summary": dict(artifact_metadata),
        "training_summary": calibrated.training_summary,
        "abstain_rule": calibrated.abstain_rule_summary,
        "component_scope": "block-local",
        "smoke_mode": smoke_limit is not None,
        "max_query_groups_per_table": smoke_limit,
        **({"out_of_fold": out_of_fold} if out_of_fold is not None else {}),
    }
    _write_json(output_dir / "linker_training_report.json", result)
    return result


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return parsed


def _fold_count(value: str) -> int:
    parsed = int(value)
    if parsed == 1 or parsed < 0:
        raise argparse.ArgumentTypeError("must be 0 (off) or at least 2")
    return parsed


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--gate-cutoffs",
        nargs=2,
        metavar=("T_FULL", "T_INIT"),
        type=float,
        required=True,
        help="Link above these ranker probabilities for full-name and initial-only queries.",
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
    parser.add_argument(
        "--oof-folds",
        type=_fold_count,
        default=0,
        help="Also report block-grouped K-fold out-of-fold ranker metrics (K >= 2; adds K refits; 0 = off).",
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
