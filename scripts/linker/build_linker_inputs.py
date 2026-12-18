"""Build supervised fit_pool queries and ORCID-hidden seed assignments."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections.abc import Collection
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from s2and import __version__
from s2and._atomic_io import exclusive_file_lock, rename_with_retry
from s2and._sha256 import sha256_file
from s2and.arrow_inputs import ArrowDataset
from s2and.incremental_linking.contracts import canonical_json_digest
from s2and.incremental_linking.policy import NAME_COUNTS_MANIFEST_SHA256_FIELD
from s2and.incremental_linking_training.data_loading import load_clusterer
from s2and.production_bundle_contract import (
    CLOSE_PAIR_FIELDS,
    PAIRWISE_ONLY_BUNDLE_KIND,
    PAIRWISE_ONLY_MANIFEST_FILES,
    infer_bundle_kind,
)
from s2and.production_model import load_production_model, pairwise_bundle_binding
from s2and.subblocking import _make_subblocks_with_telemetry_arrow_rust
from scripts.common.arrow_roots import _replace_json, fit_work_path, read_json_object, resolved_manifest_artifact_path
from scripts.common.block_roles import BLOCK_BINDINGS_FIELD, ROLE_SHA256_FIELD, load_block_roles, normalize_block_key
from scripts.common.bundle_hashes import hash_directory
from scripts.common.distance_policy import DISTANCE_POLICY_VERSION
from scripts.common.identity_ledger import IdentityLedger, load_identity_ledger
from scripts.common.linker_seeds import read_seed_components
from scripts.common.orcid_free_arrow import write_orcid_free_dataset
from scripts.common.stage0_invariants import read_fit_pool_queries
from scripts.linker.build_linker_task_tables import _read_signatures

BATCHING_THRESHOLD = 15_000


def build_linker_inputs(
    ledger: IdentityLedger,
    blocks: Collection[str],
    output_dir: Path,
    model_path: Path,
    *,
    batching_threshold: int = BATCHING_THRESHOLD,
    queries_per_block: int = 300,
    seed: int = 20261123,
    n_jobs: int = 1,
) -> dict[str, dict[str, Any]]:
    """Build or resume inputs for the supplied frozen fit_pool blocks."""
    if min(queries_per_block, n_jobs, batching_threshold) < 1:
        raise ValueError("Expected positive query and thread counts")
    roles = ledger.roles
    requested = {normalize_block_key(block) for block in blocks}
    if not requested or len(blocks) != len(requested):
        raise ValueError("Supply unique frozen blocks")
    for block in sorted(requested):
        if roles.role_for(block) != "fit_pool":
            raise ValueError(f"{block!r} is outside fit_pool")
    directories = ledger.evidence.dataset_dirs(requested)
    pairwise_binding_digest = canonical_json_digest(pairwise_bundle_binding(model_path))
    model_manifest = read_json_object(model_path / "manifest.json")
    model_config = read_json_object(model_path / PAIRWISE_ONLY_MANIFEST_FILES["clusterer_config"])
    pairwise_only = infer_bundle_kind(model_manifest["sha256"]) == PAIRWISE_ONLY_BUNDLE_KIND
    index_digest = ledger.evidence.name_counts_index_sha256
    model_index_digest = model_config["feature_contract"].get(NAME_COUNTS_MANIFEST_SHA256_FIELD)
    if model_index_digest is not None and model_index_digest != index_digest:
        raise ValueError("Linker seeding model uses a different name-counts index")
    cluster_model = model_config["cluster_model"]
    common_binding = {
        ROLE_SHA256_FIELD: roles.sha256,
        "index_sha256": index_digest,
        "model_sha256": hash_directory(model_path)[2],
        "name_counts_index_sha256": index_digest,
        "pairwise_bundle_binding_digest": pairwise_binding_digest,
        "distance_policy_version": DISTANCE_POLICY_VERSION,
        "feature_contract_version": model_manifest["feature_contract_version"],
        "seeding_eps": float(cluster_model["eps"]),
        "seeding_batching_threshold": batching_threshold,
        "use_default_constraints_as_supervision": model_config["use_default_constraints_as_supervision"],
        "s2and_version": __version__,
    }
    if "close_pair_bonus" in cluster_model:
        common_binding["seeding_close_pair"] = {field: float(cluster_model[field]) for field in CLOSE_PAIR_FIELDS}
    if "large_merge_eps" in cluster_model:
        common_binding["seeding_large_merge"] = {
            "large_merge_eps": float(cluster_model["large_merge_eps"]),
            "large_merge_min_size": int(cluster_model["large_merge_min_size"]),
        }
    output_dir = output_dir.resolve()
    work = fit_work_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs_path = output_dir / "inputs.json"
    model = None
    counts: dict[str, dict[str, Any]] = {}
    for block, arrow_dir in sorted(directories.items()):
        name = block.replace(" ", "_")
        target = output_dir / name
        seed_path = target / "seeds.parquet"
        query_path = target / "queries.json"
        expected_files = [seed_path, query_path]
        with (
            exclusive_file_lock(work / f".{name}.lock"),
            ArrowDataset.open(arrow_dir, require_specter=True, require_name_counts_index=True) as arrow,
        ):
            arrow_manifest = arrow_dir / "manifest.json"
            index_path = resolved_manifest_artifact_path(
                arrow_manifest, read_json_object(arrow_manifest)["paths"]["name_counts_index"], key="name_counts_index"
            )
            if sha256_file(index_path / "manifest.json") != index_digest:
                raise ValueError(f"Linker input name-counts index does not match intake for {block!r}")
            with exclusive_file_lock(work / ".inputs.lock"):
                path = output_dir / "inputs_binding.json"
                if not path.is_file():
                    _replace_json(path, common_binding)
                elif read_json_object(path) != common_binding:
                    raise ValueError(f"Existing linker inputs differ in model, index, roles, or seeding: {output_dir}")
            binding = {
                "generation": arrow.generation_id,
                **common_binding,
                BLOCK_BINDINGS_FIELD: roles.bindings_for({block}),
                "queries_per_block": queries_per_block,
                "seed": seed,
                "batching_threshold": batching_threshold,
            }
            record: dict[str, Any]
            if target.exists():
                record = read_json_object(target / "manifest.json")
                if record["binding"] != binding or record["files"] != {
                    path.name: sha256_file(path) for path in expected_files
                }:
                    raise ValueError(f"Existing linker inputs have changed: {target}")
                frozen_queries = read_fit_pool_queries(query_path, block, record)
                if overlap := frozen_queries & read_seed_components(seed_path).keys():
                    raise ValueError(
                        f"Query signatures in assignments for {block!r}: {sorted(overlap)[:5]}. Rebuild linker inputs."
                    )
            else:
                signatures = _read_signatures(arrow, block)
                view = ledger.for_block(block, dataset_dir=arrow_dir)
                view.require_signatures(signatures.keys())
                decisions = {sid: view.eligibility(sid) for sid in signatures}
                eligible = {sid for sid, decision in decisions.items() if decision.fit_ok}
                scored = {sid for sid, decision in decisions.items() if decision.score_orcid is not None}
                request_stats: dict[str, Any] = {}
                # Keep enough scored mentions to label seeds.
                limit = min(queries_per_block, len(scored) // 2)
                queries = sorted(
                    scored, key=lambda sid: (hashlib.sha256(f"{seed}:{block}:{sid}".encode()).digest(), sid)
                )[:limit]
                query_set = set(queries)
                remaining = sorted(eligible - query_set)
                if not eligible:
                    rows = []
                    components = 0
                    request_stats["empty_reason"] = "no_eligible_signatures"
                elif not remaining:
                    raise ValueError(f"No seed signatures remain in {block!r}")
                else:
                    if model is None:
                        if pairwise_only:
                            model = load_clusterer(model_path, n_jobs=n_jobs)
                        else:
                            # Keep the production linker for attachment between oversized subblocks.
                            model = load_production_model(model_path, n_jobs=n_jobs)
                    free = write_orcid_free_dataset(arrow_dir, work / "orcid_free_arrow" / name)
                    with ArrowDataset.open(free, require_specter=True, require_name_counts_index=True) as hidden:
                        prediction_blocks = {block: remaining}
                        if pairwise_only and len(remaining) > batching_threshold:
                            # The pairwise stage has no linker for attachment between subblocks.
                            prediction_blocks, _, _ = _make_subblocks_with_telemetry_arrow_rust(
                                hidden,
                                remaining,
                                maximum_size=batching_threshold,
                                first_k_letter_counts_sorted=model._subblocking_prefix_counts(),
                                graph_subblocking_config=model._subblocking_graph_config(),
                                graph_subblocking_random_seed=int(model.random_state or 0),
                                use_orcid_subblocking=False,
                            )
                        clusters, _ = model.predict_from_arrow(
                            prediction_blocks, hidden, batching_threshold=batching_threshold
                        )
                    rows = [(sid, str(cid)) for cid, members in clusters.items() for sid in members]
                    if sorted(sid for sid, _ in rows) != remaining:
                        raise ValueError(f"Prediction coverage differs from the requested signatures for {block!r}")
                    components = len({cid for _, cid in rows})
                staging = Path(tempfile.mkdtemp(dir=work, prefix=f".{name}."))
                pq.write_table(
                    pa.table(
                        {
                            "signature_id": pa.array([sid for sid, _ in rows], type=pa.string()),
                            "component_key": pa.array([cid for _, cid in rows], type=pa.string()),
                        }
                    ),
                    staging / seed_path.name,
                )
                _replace_json(staging / query_path.name, queries)
                record = {
                    "binding": binding,
                    "files": {path.name: sha256_file(staging / path.name) for path in expected_files},
                    "counts": {
                        "queries": len(queries),
                        "assigned_signatures": len(rows),
                        "components": components,
                        **request_stats,
                    },
                }
                _replace_json(staging / "manifest.json", record)
                rename_with_retry(staging, target)
        counts[block] = record["counts"]
        with exclusive_file_lock(work / ".inputs.lock"):
            entries = read_json_object(inputs_path) if inputs_path.is_file() else {}
            entries[block] = {
                "input_manifest": (target / "manifest.json").relative_to(output_dir).as_posix(),
                "seeds": seed_path.relative_to(output_dir).as_posix(),
                "queries": query_path.relative_to(output_dir).as_posix(),
            }
            _replace_json(inputs_path, entries)
    return counts


def main(argv: list[str] | None = None) -> int:
    """Build frozen seed partitions and query lists."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity-evidence", type=Path, required=True)
    parser.add_argument("--block-role-assignments", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--batching-threshold", type=int, default=BATCHING_THRESHOLD)
    parser.add_argument("--queries-per-block", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args(argv)
    roles = load_block_roles(args.block_role_assignments)
    ledger = load_identity_ledger(args.identity_evidence, roles)
    required = ledger.role_blocks("fit_pool")
    counts = build_linker_inputs(
        ledger,
        required,
        args.output_dir,
        args.model_path,
        batching_threshold=args.batching_threshold,
        queries_per_block=args.queries_per_block,
        seed=args.seed,
        n_jobs=args.n_jobs,
    )
    print(json.dumps(counts, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
