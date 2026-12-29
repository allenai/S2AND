"""Replay one frozen Arrow request at explicit cuts with hidden ORCIDs.

Use evaluate_clustering for complete release roles. The single-request CLI
is for development diagnostics and bounded smoke tests only.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import math
import os
import pickle
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from s2and._atomic_io import replace_json, write_fresh_json
from s2and._sha256 import sha256_file as _hash_file
from s2and.arrow_inputs import ArrowDataset
from s2and.corrections.block_corrections import arrow_small_block_signatures, year_gap_split_enabled
from s2and.incremental_linking.attach_reuse import AttachReuse
from s2and.incremental_linking.contracts import canonical_json_digest
from s2and.model.classic import _block_labels_for_eps_grid, _eps_grid_dataset
from s2and.prediction_state import PredictionState
from s2and.production_model import pairwise_bundle_binding
from scripts.common.block_roles import BLOCK_BINDINGS_FIELD, load_block_roles, normalize_block_key
from scripts.common.distance_policy import DISTANCE_POLICY_VERSION
from scripts.common.identity_ledger import IdentityLedger, load_identity_ledger
from scripts.common.orcid_free_arrow import read_blocks, write_orcid_free_dataset
from scripts.eps.clustering_metrics import block_score, first_names

# Earlier sweeps renumbered components before attachment, changing tie resolution.
CLUSTERING_SOURCE = "production-block-labels-v1"


def assignment_file(eps: float) -> Path:
    """Return the assignment path relative to one dataset sweep."""
    return Path("assignments") / f"assignments_eps_{str(eps).replace('.', 'p')}.parquet"


@dataclass(frozen=True)
class CachedBlockClusters:
    """One subblock with the production cluster label of each signature at every swept EPS."""

    signature_ids: list[str]
    labels_by_eps: dict[float, list[int]]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity-evidence", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--arrow-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True, help="Complete native production bundle path.")
    parser.add_argument("--block-role-assignments", type=Path, required=True, help="Frozen block roles.")
    parser.add_argument("--role", choices=["eps_cal", "dev_test"], default="eps_cal")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--distance-cache-dir", type=Path, default=None)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--total-ram-bytes", type=int, default=48 * 1024**3)
    parser.add_argument("--batching-threshold", type=int, required=True, help="Maximum size of a subblock.")
    parser.add_argument("--pair-chunk-size", type=int, default=1_000_000)
    parser.add_argument("--eps-values", nargs="+", type=float, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Plan subblocks and pair counts without pairwise work.")
    parser.add_argument(
        "--compute-missing-dists",
        action="store_true",
        help="Compute and cache missing Arrow/Rust pairwise distance matrices. Without this, missing caches fail fast.",
    )
    parser.add_argument("--overwrite-dists", action="store_true")
    parser.add_argument(
        "--max-subblocks",
        type=int,
        default=None,
        help="Optional smoke limit on the bulk route.",
    )
    parser.add_argument(
        "--allow-full-run",
        action="store_true",
        help="Permit --compute-missing-dists without --max-subblocks.",
    )
    parser.add_argument(
        "--subblock-selection",
        choices=["gold-heavy", "smallest"],
        default="gold-heavy",
        help="Ordering used with --max-subblocks.",
    )
    parser.add_argument("--write-assignments", action="store_true")
    parser.add_argument(
        "--route",
        choices=["production", "bulk"],
        default="production",
        help=(
            "production scores predict_from_arrow output: bulk clustering from cached distances, then the "
            "no-middle reunite step and initial-only attachment through the linker. bulk scores bulk "
            "clustering of each target subblock alone, for --max-subblocks smoke runs and diagnostics."
        ),
    )
    return parser.parse_args(argv)


def eps_grid(values: Sequence[float]) -> list[float]:
    """Use only the declared grid, including for diagnostic and single-cut runs."""
    if not values or not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
        raise ValueError("EPS values must be finite and within [0, 1]")
    return sorted(set(values))


def _validate_args(args: argparse.Namespace) -> None:
    """Validate cheap CLI invariants before doing I/O."""

    for option in ("n_jobs", "total_ram_bytes", "batching_threshold", "pair_chunk_size", "max_subblocks"):
        value = getattr(args, option)
        if value is not None and value <= 0:
            raise ValueError(f"--{option.replace('_', '-')} must be positive")
    if args.compute_missing_dists and args.max_subblocks is None and not args.allow_full_run:
        raise ValueError("--compute-missing-dists requires --max-subblocks or explicit --allow-full-run")
    if args.route == "production" and args.max_subblocks is not None:
        raise ValueError("--route production clusters whole blocks; use --route bulk with --max-subblocks")
    if args.role not in ("eps_cal", "dev_test"):
        raise ValueError("Grid sweeps are restricted to development roles")


def _plan_subblocks(
    args: argparse.Namespace,
    clusterer: Any,
    block_dict: dict[str, list[str]],
    gold: Mapping[str, str],
    arrow_dataset: ArrowDataset,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Plan exactly the subblocks used by production on the ORCID-free request."""
    state = PredictionState()
    subblocks, _ = clusterer._build_arrow_subblocked_block_dict(
        block_dict,
        arrow_dataset,
        batching_threshold=args.batching_threshold,
        cluster_seeds_require={},
        use_orcid_subblocking=False,
        prediction_state=state,
    )
    rows: list[dict[str, Any]] = [
        {
            "block_key": key,
            "signature_count": len(ids),
            "label_count": sum(sid in gold for sid in ids),
            "pair_count": len(ids) * (len(ids) - 1) // 2,
        }
        for key, ids in sorted(subblocks.items())
    ]
    if args.max_subblocks is not None:
        if args.subblock_selection == "gold-heavy":
            rows.sort(key=lambda row: (-row["label_count"], row["pair_count"]))
        else:
            rows.sort(key=lambda row: (not row["label_count"], row["pair_count"]))
        rows = rows[: args.max_subblocks]
    selected = {str(row["block_key"]): subblocks[str(row["block_key"])] for row in rows}
    return selected, {
        "dataset": args.dataset,
        "batching_threshold": args.batching_threshold,
        "executed_signature_count": sum(len(ids) for ids in selected.values()),
        "executed_pair_count": sum(row["pair_count"] for row in rows),
        "subblocking_telemetry": state.telemetry["rust_arrow_subblocking"],
        "subblocks": rows,
    }


def _cache_metadata(
    args: argparse.Namespace,
    block_key: str,
    signature_ids: list[str],
    arrow_generation_id: str,
) -> dict[str, Any]:
    """Return metadata that must match for a cached distance vector."""

    from s2and import __version__ as s2and_version

    return {
        "dataset": args.dataset,
        "pairwise_model_sha256": args.pairwise_model_sha256,
        "arrow_root": str(args.arrow_root.resolve()),
        "arrow_generation_id": arrow_generation_id,
        "block_key": block_key,
        "signature_count": len(signature_ids),
        "signature_ids_digest": hashlib.sha1("\n".join(signature_ids).encode()).hexdigest(),
        "pair_count": len(signature_ids) * (len(signature_ids) - 1) // 2,
        "use_orcid_subblocking": False,
        "suppress_orcid_constraints": True,
        "orcid_feature_ids_hidden": True,
        # Hidden ORCIDs waive nothing. The loaded model holds the class default.
        "orcid_name_waiver": None,
        "distance_source": "arrow-rust",
        "distance_policy_version": DISTANCE_POLICY_VERSION,
        # A release can change the name rules, and with them the distances.
        "s2and_version": s2and_version,
    }


def _distance_model_digest(model_path: Path, clusterer: Any) -> str:
    """Bind the two boosters, ordered features and constraints used for masked pair scoring."""
    return canonical_json_digest(
        {
            **pairwise_bundle_binding(model_path),
            "use_default_constraints_as_supervision": clusterer.use_default_constraints_as_supervision,
            "dont_merge_cluster_seeds": clusterer.dont_merge_cluster_seeds,
        }
    )


def _distance_cache_path(cache_dir: Path, dataset: str, index: int, block_key: str) -> Path:
    """Return the cache path for one subblock."""

    return cache_dir / f"{dataset}_{index:03d}_{hashlib.sha1(block_key.encode()).hexdigest()[:12]}.pkl"


def _load_cached_distance(path: Path, expected: Mapping[str, Any]) -> np.ndarray:
    """A different request, model or scoring policy requires a fresh cache."""
    with path.open("rb") as infile:
        payload = pickle.load(infile)
    if payload["metadata"] != expected:
        raise ValueError(f"Incompatible distance cache at {path}. Recompute with the current inputs.")
    dist = payload["dist"]
    if dist.shape != (expected["pair_count"],):
        raise ValueError(f"Expected a condensed vector of {expected['pair_count']} distances for {path}")
    return dist


def _build_arrow_featurizer(
    clusterer: Any,
    arrow_dataset: ArrowDataset,
    signature_ids: Sequence[str],
) -> Any:
    """Build a Rust featurizer from the retained Arrow dataset."""

    from s2and.feature_port import build_rust_featurizer_from_arrow_dataset

    return build_rust_featurizer_from_arrow_dataset(
        arrow_dataset,
        signature_ids=signature_ids,
        name_tuples=None,
        preprocess=True,
        num_threads=int(clusterer.n_jobs),
        use_orcid_id=False,
    )


def _block_distances(
    args: argparse.Namespace,
    clusterer: Any,
    featurizer: Any,
    members: list[str],
    path: Path,
    metadata: dict[str, Any],
) -> np.ndarray:
    """Load or compute one matrix. Commit it before linkage so an interrupted sweep can resume."""
    if path.exists() and not args.overwrite_dists:
        return _load_cached_distance(path, metadata)
    if not args.compute_missing_dists:
        raise SystemExit(f"Missing distance cache {path}. Pass --compute-missing-dists to compute it.")
    key = metadata["block_key"]
    started = time.perf_counter()
    dist = clusterer.make_distance_matrices_from_rust_featurizer(
        {key: members}, featurizer, pair_chunk_size=args.pair_chunk_size, total_ram_bytes=args.total_ram_bytes
    )[key]
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / "matrix.pkl"
        with staged.open("wb") as outfile:
            pickle.dump({"metadata": metadata, "dist": dist}, outfile, protocol=pickle.HIGHEST_PROTOCOL)
        staged.replace(path)
    logging.info("Cached %d distances for %s in %.3fs", len(dist), key, time.perf_counter() - started)
    return dist


def _cluster_cached_blocks(
    *,
    args: argparse.Namespace,
    clusterer: Any,
    selected_subblocks: dict[str, list[str]],
    cache_dir: Path,
    arrow_dataset: ArrowDataset,
    eps_values: Sequence[float],
) -> dict[str, CachedBlockClusters]:
    """Share one featurizer across distance scoring and repairs, keeping one matrix live at a time."""
    blocks = {}
    paths = {}
    clustered = {}
    for index, (key, members) in enumerate(selected_subblocks.items()):
        if len(members) > 1:
            clustered[key] = members
            paths[key] = _distance_cache_path(cache_dir, args.dataset, index, key)
        else:
            blocks[key] = CachedBlockClusters(members, {eps: [0] * len(members) for eps in eps_values})

    if clustered:
        featurizer = _build_arrow_featurizer(
            clusterer, arrow_dataset, [sid for members in clustered.values() for sid in members]
        )

        def distances(key: str) -> np.ndarray:
            members = clustered[key]
            metadata = _cache_metadata(args, key, members, arrow_dataset.generation_id)
            path = paths[key]
            return _block_distances(args, clusterer, featurizer, members, path, metadata)

        # The year-gap correction uses the original surname block, before subblocking.
        small = None
        if year_gap_split_enabled(clusterer):
            with arrow_dataset.use() as lease:
                small = arrow_small_block_signatures(
                    lease, {"request": [sid for members in selected_subblocks.values() for sid in members]}
                )
        # Each load unpickles a fresh vector or finishes committing it before
        # returning. Linkage can use that private buffer as its workspace.
        for key, cuts in _block_labels_for_eps_grid(
            clusterer,
            clustered,
            _eps_grid_dataset(featurizer),
            distances,
            eps_values,
            small_block_signatures=small,
            preserve_input=False,
        ):
            blocks[key] = CachedBlockClusters(clustered[key], {eps: values.tolist() for eps, values in cuts.items()})
    return blocks


def _cluster_assignments_for_eps(
    *,
    eps: float,
    cluster_blocks: Mapping[str, CachedBlockClusters],
) -> dict[str, str]:
    """Return the bulk cluster of every signature in the given subblocks at one EPS."""

    assignments: dict[str, str] = {}
    for block_key, block in sorted(cluster_blocks.items()):
        for signature_id, label in zip(block.signature_ids, block.labels_by_eps[float(eps)], strict=True):
            assignments[str(signature_id)] = f"{block_key}_{label}"
    return assignments


def _attach_for_eps(
    *,
    eps: float,
    clusterer: Any,
    block_dict: Mapping[str, list[str]],
    cluster_blocks: Mapping[str, CachedBlockClusters],
    arrow_dataset: ArrowDataset,
    args: argparse.Namespace,
    attach_reuse: AttachReuse | None = None,
) -> dict[str, str]:
    """Run production attachment for an oversized request at one EPS.

    Production subblocks each block, clusters the full-name subblocks in bulk, reunites no-middle
    records that the size cap split, and attaches initial-only groups through the linker. The bulk
    clusters were computed once for every EPS; the later steps run production code at this EPS.
    """

    def bulk_clusters(groups: Mapping[str, list[str]]) -> dict[str, list[str]]:
        clusters: dict[str, list[str]] = defaultdict(list)
        for subblock_key in sorted(groups):
            members = [str(signature_id) for signature_id in groups[subblock_key]]
            block = cluster_blocks.get(subblock_key)
            # Exact reuse needs the cached clusters to cover the same members in the same order.
            if block is None or block.signature_ids != members:
                raise ValueError(f"No cached clusters match production subblock {subblock_key!r}")
            for signature_id, label in zip(members, block.labels_by_eps[float(eps)], strict=True):
                clusters[f"{subblock_key}_{label}"].append(signature_id)
        return dict(clusters)

    # Residual clustering inside attachment passes uses the model's own EPS.
    clusterer.cluster_model.set_params(eps=eps)
    clusters, _ = clusterer._predict_from_arrow_request(
        block_dict,
        arrow_dataset,
        batching_threshold=args.batching_threshold,
        total_ram_bytes=args.total_ram_bytes,
        bulk_clusters=bulk_clusters,
        attach_reuse=attach_reuse,
    )
    assignments: dict[str, str] = {}
    for cluster_id, members in clusters.items():
        for signature_id in members:
            if str(signature_id) in assignments:
                raise ValueError(f"Production prediction placed {signature_id} in two clusters")
            assignments[str(signature_id)] = str(cluster_id)
    if set(assignments) != {str(signature_id) for members in block_dict.values() for signature_id in members}:
        raise ValueError("Production prediction must assign every block signature")
    return assignments


def _configure_runtime_environment(args: argparse.Namespace) -> None:
    """Configure thread environment variables."""

    os.environ["OMP_NUM_THREADS"] = str(args.n_jobs)
    os.environ["RAYON_NUM_THREADS"] = str(args.n_jobs)


def run(
    args: argparse.Namespace, ledger: IdentityLedger | None = None, *, dataset_root: Path | None = None
) -> dict[str, Any]:
    """Plan or evaluate a request. Every scoring path uses the same frozen identity ledger."""
    from s2and.production_model import _load_calibrated_pairwise_model, load_production_model

    _validate_args(args)
    cuts = eps_grid(args.eps_values)
    _configure_runtime_environment(args)
    output_dir = args.output_dir.resolve()
    if (output_dir / "summary.json").exists():
        raise FileExistsError("Use a fresh sweep output; reuse --distance-cache-dir for unchanged distances")
    roles = ledger.roles if ledger else load_block_roles(args.block_role_assignments)
    block = normalize_block_key(args.dataset)
    if roles.role_for(block) != args.role:
        raise ValueError(f"Dataset {args.dataset!r} is not in the frozen {args.role} pool")
    ledger = ledger or load_identity_ledger(args.identity_evidence, roles)
    if (
        ledger.evidence.snapshot_root != args.arrow_root.resolve()
        or ledger.evidence.blocks[block]["dataset"] != args.dataset
    ):
        raise ValueError("Expected the exact dataset and snapshot frozen in the identity ledger")
    screen = getattr(args, "screen", False)
    if screen and (args.route != "production"):
        raise ValueError("Pairwise screens are for non-giant development blocks only")
    clusterer = _load_calibrated_pairwise_model(args.model_path) if screen else load_production_model(args.model_path)
    clusterer.n_jobs = args.n_jobs
    clusterer.suppress_orcid = True
    dataset_root = dataset_root or ledger.evidence.dataset_dirs([block])[block]
    eligible = ledger.for_block(block, dataset_dir=dataset_root)
    gold = eligible.scored()
    output_dir.mkdir(parents=True, exist_ok=True)
    with ArrowDataset.open(dataset_root, require_specter=True, require_name_counts_index=True) as arrow:
        blocks = read_blocks(arrow)
        ids = [sid for members in blocks.values() for sid in members]
        eligible.require_signatures(ids)
        if len(ids) != len(set(ids)) or len(blocks) != 1 or normalize_block_key(next(iter(blocks))) != block:
            raise ValueError(f"Expected a single frozen request with distinct signatures for {block!r}")
        if screen and len(ids) > args.batching_threshold:
            raise ValueError("Pairwise screens must exclude blocks requiring attachment")
        subblocks, plan = _plan_subblocks(args, clusterer, blocks, gold, arrow)
        plan.update(
            {
                **ledger.bindings,
                BLOCK_BINDINGS_FIELD: roles.bindings_for({block}),
                "role": args.role,
                "model_manifest_sha256": _hash_file(args.model_path / "manifest.json"),
                "reference_signatures": len(gold),
                "limited_run": args.max_subblocks is not None,
                "use_orcid_subblocking": False,
                "suppress_orcid_constraints": True,
                "eps_values": cuts,
                "arrow_generation_id": arrow.generation_id,
                "clustering_source": CLUSTERING_SOURCE,
                "route": "screen" if screen else args.route,
                "distance_policy_version": DISTANCE_POLICY_VERSION,
            }
        )
        replace_json(output_dir / "plan.json", plan, private=True)
        if args.dry_run:
            return {"plan": plan}
        args.pairwise_model_sha256 = _distance_model_digest(args.model_path, clusterer)
        cache_dir = args.distance_cache_dir or output_dir / "distance_caches"
        original_batch_size = clusterer.batch_size
        clusterer.batch_size = args.pair_chunk_size
        cluster_blocks = _cluster_cached_blocks(
            args=args,
            clusterer=clusterer,
            selected_subblocks=subblocks,
            cache_dir=cache_dir,
            arrow_dataset=arrow,
            eps_values=cuts,
        )
        clusterer.batch_size = original_batch_size
    # Only subblocked requests have an attachment pass. The cached clustering
    # already includes production repair on every other request.
    attach = args.route == "production" and len(ids) > args.batching_threshold
    names = first_names(dataset_root, gold)
    scores = []
    outputs = {}
    if args.write_assignments:
        (output_dir / "assignments").mkdir(exist_ok=True)
    with contextlib.ExitStack() as stack:
        if attach:
            masked = write_orcid_free_dataset(dataset_root, output_dir / "orcid_free_arrow")
            request = stack.enter_context(
                ArrowDataset.open(masked, require_specter=True, require_name_counts_index=True)
            )
            reuse = stack.enter_context(AttachReuse())
        for eps in cuts:
            if attach:
                assignments = _attach_for_eps(
                    eps=eps,
                    clusterer=clusterer,
                    block_dict=blocks,
                    cluster_blocks=cluster_blocks,
                    arrow_dataset=request,
                    args=args,
                    attach_reuse=reuse,
                )
            else:
                assignments = _cluster_assignments_for_eps(eps=eps, cluster_blocks=cluster_blocks)
            if args.max_subblocks is None:
                eligible.require_signatures(assignments)
            reference = (
                gold if args.max_subblocks is None else {sid: v for sid, v in gold.items() if sid in assignments}
            )
            scores.append({"eps": eps, **block_score(reference, assignments, names)})
            if args.write_assignments:
                relative = assignment_file(eps)
                path = output_dir / relative
                pd.DataFrame({"signature_id": list(assignments), "cluster_id": list(assignments.values())}).to_parquet(
                    path, index=False
                )
                outputs[str(relative)] = _hash_file(path)
    # Publish plan and scores together. A dry run or interrupted sweep has no completion record.
    summary = {"plan": plan, "rows": scores, "outputs": outputs}
    write_fresh_json(output_dir / "summary.json", summary, private=True)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    """Run a diagnostic sweep for one dataset."""
    logging.basicConfig(level=logging.INFO)
    plan = run(parse_args(argv))["plan"]
    print(
        json.dumps(
            {key: plan[key] for key in ("dataset", "executed_signature_count", "executed_pair_count", "eps_values")}
        )
    )


if __name__ == "__main__":
    main()
