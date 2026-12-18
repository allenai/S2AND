"""Freeze native top-25 linker training windows for fit_pool."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from s2and import feature_port  # noqa: E402
from s2and._sha256 import sha256_file  # noqa: E402
from s2and.arrow_inputs import ArrowDataset  # noqa: E402
from s2and.incremental_linking.contracts import DEFAULT_RETRIEVAL_TOP_K  # noqa: E402
from s2and.incremental_linking.feature_block_arrow import temporary_cluster_seed_sidecars  # noqa: E402
from scripts.common.arrow_roots import read_json_object, relative_artifact_path  # noqa: E402
from scripts.common.block_roles import (  # noqa: E402
    ROLE_SHA256_FIELD,
    load_block_roles,
    normalize_block_key,
)
from scripts.common.identity_ledger import BlockEligibility, load_identity_ledger  # noqa: E402
from scripts.common.linker_seeds import members_by_component, read_seed_components  # noqa: E402
from scripts.common.stage0_invariants import (  # noqa: E402
    require_linker_input_binding,
    require_linker_input_receipt,
    require_linker_task_binding,
)

TASK_MANIFEST = "linker_tasks.json"
_PLAN_BATCH_SIZE = 128
TASK_COLUMNS = (
    "dataset",
    "query_group_id",
    "query_signature_id",
    "query_view",
    "query_author",
    "query_first_token",
    "query_author_middle",
    "candidate_component_key",
    "retrieval_rank",
    "retrieval_score",
    "label",
    "candidate_gold_scored",
    "gold_safe_target",
    "query_gold_scored",
    "whole_author_holdout",
)


def _read_signatures(arrow: ArrowDataset, block: str) -> dict[str, str]:
    signatures: dict[str, str] = {}
    with arrow.use() as lease, lease.open_file("signatures") as infile, pa.PythonFile(infile, mode="r") as source:
        reader = ipc.open_file(source)
        columns = ["signature_id", "author_block", "author_middle"]
        for index in range(reader.num_record_batches):
            for row in reader.get_batch(index).select(columns).to_pylist():
                sid = row["signature_id"]
                if (
                    sid.startswith("visibleq:")
                    or normalize_block_key(row["author_block"]) != block
                    or sid in signatures
                ):
                    raise ValueError(f"Expected unique real signatures from {block!r}, found {sid!r}")
                signatures[sid] = row["author_middle"] or ""
    return signatures


def _freeze_block_rows(
    arrow: ArrowDataset,
    *,
    seeds: Mapping[str, str],
    query_ids: Sequence[str],
    eligibility: BlockEligibility,
    holdout_fraction: float,
    seed: int,
    n_jobs: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    block = eligibility.block
    if eligibility.role != "fit_pool":
        raise ValueError("Only fit_pool can supply training windows")
    signatures = _read_signatures(arrow, block)
    if missing := (set(seeds) | set(query_ids)) - signatures.keys():
        raise ValueError(f"{block!r} inputs reference missing signatures: {sorted(missing)[:5]}")
    query_set = set(query_ids)
    if len(query_set) != len(query_ids) or query_set & seeds.keys():
        raise ValueError(f"Queries in {block!r} must be unique and absent from the pre-attachment seeds")
    eligibility.require_signatures(signatures.keys())
    decisions = {sid: eligibility.eligibility(sid) for sid in signatures}
    eligible = {sid for sid, decision in decisions.items() if decision.fit_ok}
    if query_set - eligible:
        raise ValueError(f"Ineligible query in {block!r}")
    scored = {sid: decision.score_orcid for sid, decision in decisions.items() if decision.score_orcid is not None}
    if unscored := query_set - scored.keys():
        raise ValueError(f"Unscored fitting queries in {block!r}: {sorted(unscored)[:5]}")
    if len(query_set) > len(scored) // 2:
        raise ValueError(f"Fitting queries take more than half the scored signatures in {block!r}")
    expected_seeds = eligible - query_set
    if seeds.keys() != expected_seeds:
        raise ValueError(
            f"Fitting seed coverage differs in {block!r}: "
            f"missing={sorted(expected_seeds - seeds.keys())[:5]}, "
            f"ineligible={sorted(seeds.keys() - expected_seeds)[:5]}"
        )
    queries = query_ids
    members = members_by_component(seeds)
    components_by_orcid: dict[str, set[str]] = defaultdict(set)
    for sid, component in seeds.items():
        decision = decisions[sid]
        for orcid in decision.identities:
            components_by_orcid[orcid].add(component)
    representatives = {component: component_members[0] for component, component_members in members.items()}
    safe_components: dict[str, set[str]] = defaultdict(set)
    safe_targets: set[str] = set()
    for component, component_members in members.items():
        if (label := eligibility.component_label(component_members)) is not None:
            safe_targets.add(component)
            safe_components[label].add(component)
    eligible_authors = {scored[q] for q in queries if q in scored and scored[q] in safe_components}
    ordered_authors = sorted(
        eligible_authors, key=lambda orcid: hashlib.sha256(f"{seed}:{block}:{orcid}".encode()).hexdigest()
    )
    heldout_authors = set(ordered_authors[: round(holdout_fraction * len(ordered_authors))])
    counts: Counter[str] = Counter(short_windows=0)
    rows = []
    if queries:
        with temporary_cluster_seed_sidecars(seeds, prefix="linker_tasks_") as paths:
            planner = feature_port._require_rust_runtime().RawBlockQueryCandidatePlanner.from_auto_queries(
                arrow.native,
                paths["cluster_seeds"],
                top_k=DEFAULT_RETRIEVAL_TOP_K,
                orcid_enabled=False,
                num_threads=n_jobs,
                prefetch_signature_ids=queries,
            )
            try:
                for start in range(0, len(queries), _PLAN_BATCH_SIZE):
                    batch = queries[start : start + _PLAN_BATCH_SIZE]
                    removed = [
                        components_by_orcid[scored[query]] if scored.get(query) in heldout_authors else set()
                        for query in batch
                    ]
                    disallows = [
                        (query, representatives[component])
                        for query, excluded in zip(batch, removed, strict=True)
                        for component in sorted(excluded)
                    ]
                    plan = planner.plan(batch, additional_cluster_seed_disallows=disallows)
                    if plan["query_signature_ids"] != batch:
                        raise ValueError(f"Native planner changed query order in {block!r}")
                    windows: dict[int, list[tuple[int, str, float, str]]] = defaultdict(list)
                    for index, rank, component, score, first_token in zip(
                        plan["row_query_signature_indices"],
                        plan["retrieval_ranks"],
                        plan["row_component_keys"],
                        plan["retrieval_scores"],
                        plan["row_query_first_tokens"],
                        strict=True,
                    ):
                        windows[index].append((int(rank), component, float(score), first_token))
                    for index, query in enumerate(batch):
                        expected = min(DEFAULT_RETRIEVAL_TOP_K, len(representatives) - len(removed[index]))
                        window = sorted(windows[index])
                        size = len(window)
                        candidate_keys = {component for _, component, _, _ in window}
                        if (
                            [rank for rank, _, _, _ in window] != list(range(1, size + 1))
                            or size > expected
                            or len(candidate_keys) != size
                            or candidate_keys - representatives.keys()
                            or candidate_keys & removed[index]
                        ):
                            raise ValueError(f"Incomplete or invalid top-25 window for {block!r} query {query!r}")
                        view = plan["query_views"][index]
                        query_orcid = scored.get(query)
                        natural_safe = safe_components.get(query_orcid or "", set())
                        is_heldout = query_orcid in heldout_authors
                        counts[view] += 1
                        counts["empty_windows"] += size == 0
                        counts["short_windows"] += 0 < size < DEFAULT_RETRIEVAL_TOP_K
                        counts["full_windows"] += size == DEFAULT_RETRIEVAL_TOP_K
                        counts["whole_author_holdout"] += is_heldout
                        counts["unscored_queries"] += query_orcid is None
                        for rank, component, score, first_token in window:
                            rows.append(
                                (
                                    block,
                                    json.dumps([block, query], ensure_ascii=False),
                                    query,
                                    view,
                                    plan["query_authors"][index],
                                    first_token,
                                    signatures[query],
                                    component,
                                    rank,
                                    score,
                                    int(component in natural_safe and not is_heldout),
                                    query_orcid is not None and component in safe_targets,
                                    bool(natural_safe) and not is_heldout,
                                    query_orcid is not None,
                                    is_heldout,
                                )
                            )
            finally:
                planner.release()
    frame = pd.DataFrame(rows, columns=pd.Index(TASK_COLUMNS))
    return frame, {"rows": len(frame), "requested_queries": len(query_ids), "planned_queries": len(queries), **counts}


def build_linker_task_tables(
    roles_path: Path,
    inputs_path: Path,
    output_dir: Path,
    *,
    holdout_fraction: float = 1 / 3,
    seed: int = 20261123,
    n_jobs: int = 1,
    blocks: Sequence[str] | None = None,
    identity_evidence: Path,
) -> dict[str, Any]:
    """Build and audit the candidate table from frozen fit_pool inputs."""
    if not math.isfinite(holdout_fraction) or not 0 <= holdout_fraction <= 1 or n_jobs < 1:
        raise ValueError("Expected a holdout fraction in [0, 1] and at least one planner thread")
    roles = load_block_roles(roles_path)
    ledger = load_identity_ledger(identity_evidence, roles)
    inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    by_block = {normalize_block_key(key): spec for key, spec in inputs.items()}
    if len(inputs) != len(by_block):
        raise ValueError("Duplicate normalized block keys in linker inputs")
    required = set(ledger.role_blocks("fit_pool"))
    if blocks is not None:
        requested = {normalize_block_key(block) for block in blocks}
        if not requested or len(requested) != len(blocks) or requested - required:
            raise ValueError("Select unique frozen linker task blocks")
        by_block = {block: spec for block, spec in by_block.items() if block in requested}
        required = requested
    if set(by_block) != required:
        raise ValueError(
            f"Linker inputs must match frozen task roles: missing={sorted(required - by_block.keys())}, "
            f"unexpected={sorted(by_block.keys() - required)}"
        )
    directories = ledger.evidence.dataset_dirs(required)
    input_binding = read_json_object(inputs_path.parent / "inputs_binding.json")
    index_sha256 = ledger.evidence.name_counts_index_sha256
    common_binding = require_linker_input_binding(roles, input_binding, index_sha256=index_sha256)
    task_binding = require_linker_task_binding(input_binding, index_sha256=index_sha256)
    receipt_binding = {**common_binding, **task_binding}
    output_dir.mkdir(parents=True, exist_ok=False)
    block_records = {}
    role_path = output_dir / "fit_pool.parquet"
    writer = None
    try:
        for block in sorted(required):
            spec = by_block[block]
            arrow_dir = directories[block]
            seed_path, query_path = (
                (inputs_path.parent / str(spec[field])).resolve() for field in ("seeds", "queries")
            )
            query_ids = json.loads(query_path.read_text(encoding="utf-8"))
            if not isinstance(query_ids, list) or any(not isinstance(query, str) or not query for query in query_ids):
                raise ValueError(f"Expected real request signature IDs in {query_path}")
            seed_digest = sha256_file(seed_path)
            eligibility = ledger.for_block(block, dataset_dir=arrow_dir)
            receipt_path = (inputs_path.parent / spec["input_manifest"]).resolve()
            require_linker_input_receipt(
                roles,
                block,
                read_json_object(receipt_path),
                receipt_binding,
                {seed_path: seed_digest, query_path: sha256_file(query_path)},
            )
            with ArrowDataset.open(arrow_dir, require_specter=True, require_name_counts_index=True) as arrow:
                frame, counts = _freeze_block_rows(
                    arrow,
                    seeds=read_seed_components(seed_path),
                    query_ids=query_ids,
                    eligibility=eligibility,
                    holdout_fraction=holdout_fraction,
                    seed=seed,
                    n_jobs=n_jobs,
                )
                block_records[block] = {
                    "arrow_dir": relative_artifact_path(arrow_dir, output_dir),
                    "arrow_generation_id": arrow.generation_id,
                    "seeds": relative_artifact_path(seed_path, output_dir),
                    "seeds_sha256": seed_digest,
                    "counts": counts,
                }
            if not frame.empty:
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(role_path, table.schema)
                writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    if not role_path.is_file():
        raise ValueError("No candidate rows in fit_pool")
    table_record = {"path": role_path.name, "sha256": sha256_file(role_path), "blocks": block_records}
    manifest = {
        ROLE_SHA256_FIELD: roles.sha256,
        **task_binding,
        "retrieval_top_k": DEFAULT_RETRIEVAL_TOP_K,
        "seed": seed,
        "holdout_fraction": holdout_fraction,
        "tables": {"fit_pool": table_record},
    }
    (output_dir / TASK_MANIFEST).write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    """Build frozen linker tables from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity-evidence", type=Path, required=True)
    parser.add_argument("--block-role-assignments", required=True, type=Path)
    parser.add_argument("--block-inputs", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--blocks", nargs="+", help="Build only these frozen task blocks.")
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args(argv)
    manifest = build_linker_task_tables(
        args.block_role_assignments,
        args.block_inputs,
        args.output_dir,
        seed=args.seed,
        n_jobs=args.n_jobs,
        blocks=args.blocks,
        identity_evidence=args.identity_evidence,
    )
    print(
        json.dumps(
            {
                role: sum(b["counts"]["rows"] for b in spec["blocks"].values())
                for role, spec in manifest["tables"].items()
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
