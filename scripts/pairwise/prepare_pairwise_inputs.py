"""Prepare current benchmark sources and exact release populations."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import orjson
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from s2and._sha256 import sha256_file  # noqa: E402
from s2and.data import ANDData, _map_fixed_pair_labels  # noqa: E402
from scripts.common.unknown_signatures import (  # noqa: E402
    load_unknown_signatures,
    validate_unknown_filename,
)
from scripts.intake.convert_to_arrow import join_canonical_benchmark_names  # noqa: E402

DATASETS = ("aminer", "arnetminer", "inspire", "kisti", "medline", "pubmed", "qian", "zbmath")
Blocks = dict[str, list[str]]
BENCHMARK_ROLES = ("train", "validation", "unused_internal_test", "external_test")


@dataclass(frozen=True)
class ModelExclusions:
    """Reserve a declared incremental scope within one source dataset."""

    reserved_block_ids: tuple[str, ...] = ()
    reserved_author_ids: tuple[str, ...] = ()
    reserved_query_paper_ids: tuple[str, ...] = ()
    rationale: str | None = None
    reference: str | None = None


def load_model_exclusions(path: Path) -> dict[str, ModelExclusions]:
    """Read dataset-keyed block, gold author, and query paper exclusions."""
    document = read(path)
    if not isinstance(document, dict):
        raise ValueError("Model exclusions must contain a dataset-keyed object")
    result = {}
    for name, row in document.items():
        if not isinstance(name, str) or not isinstance(row, dict):
            raise ValueError("Model exclusions require dataset names and objects")
        ids = {}
        for key in ("reserved_block_ids", "reserved_author_ids", "reserved_query_paper_ids"):
            values = row.get(key, [])
            if not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values):
                raise ValueError(f"Model exclusion {key} must contain nonempty string IDs: {name}")
            if len(set(values)) != len(values):
                raise ValueError(f"Duplicate model exclusion {key}: {name}")
            ids[key] = tuple(values)
        for key in ("rationale", "reference"):
            if row.get(key) is not None and not isinstance(row[key], str):
                raise ValueError(f"Model exclusion {key} must contain text: {name}")
        extra = set(row) - {*ids, "rationale", "reference"}
        if extra:
            raise ValueError(f"Unknown model exclusion fields: {name} {sorted(extra)}")
        result[name] = ModelExclusions(**ids, rationale=row.get("rationale"), reference=row.get("reference"))
    return result


def read(path: Path) -> Any:
    """Read one preparation input or report."""
    return orjson.loads(path.read_bytes())


def write(path: Path, value: object) -> None:
    """Save one preparation output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(orjson.dumps(value))


def members(clusters: dict) -> dict[str, str]:
    """Reject duplicate gold memberships."""
    result = {sid: cid for cid, row in clusters.items() for sid in row["signature_ids"]}
    if len(result) != sum(len(row["signature_ids"]) for row in clusters.values()):
        raise ValueError("Duplicate cluster membership")
    return result


def dataset_for_split(
    name: str,
    signatures: dict,
    clusters: dict,
    *,
    seed: int = 1111,
    n_jobs: int = 1,
) -> ANDData:
    """Use the real splitter without text features or predictions."""
    paper_ids = {str(signature["paper_id"]) for signature in signatures.values()}
    papers = {
        pid: {
            "paper_id": pid,
            "title": "",
            "abstract": "",
            "authors": [],
            "venue": None,
            "journal_name": None,
            "year": None,
        }
        for pid in paper_ids
    }
    # Block selection reads names, block IDs, and block sizes. Paper text has no effect.
    return ANDData(
        signatures=signatures,
        papers=papers,
        clusters=clusters,
        name=name,
        mode="train",
        preprocess=False,
        random_seed=seed,
        n_jobs=n_jobs,
        name_counts_index=None,
        name_tuples=frozenset(),
    )


def subset_clusters(clusters: dict, ids: set[str]) -> dict:
    """Preserve gold row order in a selected population."""
    return {
        cid: {**row, "signature_ids": selected}
        for cid, row in clusters.items()
        if (selected := [sid for sid in row["signature_ids"] if sid in ids])
    }


def reserve_model_scope(
    name: str,
    signatures: dict,
    clusters: dict,
    blocks: dict[str, list[str]],
    unknown: set[str],
    exclusions: ModelExclusions,
) -> tuple[set[str], dict[str, Any]]:
    """Exclude reserved blocks and their known authors and papers from model inputs."""
    reserved_blocks = set(exclusions.reserved_block_ids)
    if missing := reserved_blocks - blocks.keys():
        raise ValueError(f"Reserved blocks are absent from source: {name} {sorted(missing)}")
    labels = members(clusters)
    reserved_authors = set(exclusions.reserved_author_ids)
    if missing := reserved_authors - clusters.keys():
        raise ValueError(f"Reserved authors are absent from source: {name} {sorted(missing)}")
    reserved_papers = set(exclusions.reserved_query_paper_ids)
    source_papers = {str(row["paper_id"]) for row in signatures.values()}
    if missing := reserved_papers - source_papers:
        raise ValueError(f"Reserved query papers are absent from source: {name} {sorted(missing)}")
    reserved_members = {sid for block in reserved_blocks for sid in blocks[block]}
    reserved_authors.update(labels[sid] for sid in reserved_members if sid not in unknown)
    reserved_papers.update(str(signatures[sid]["paper_id"]) for sid in reserved_members)
    excluded = reserved_members | {
        sid
        for sid, row in signatures.items()
        if labels[sid] in reserved_authors or str(row["paper_id"]) in reserved_papers
    }
    return excluded, {
        "reserved_block_ids": sorted(reserved_blocks),
        "reserved_author_ids": sorted(reserved_authors),
        "reserved_paper_ids": sorted(reserved_papers),
        "reserved_query_paper_ids": list(exclusions.reserved_query_paper_ids),
        "rationale": exclusions.rationale,
        "reference": exclusions.reference,
    }


def development_splits(populations: Mapping[str, Blocks]) -> dict[str, list[str]]:
    """Project prepared development identities to their ordered block keys."""
    return {
        "train": list(populations["train"]),
        "val": list(populations["validation"]),
        "unused_internal_test": list(populations["unused_internal_test"]),
    }


def _new_block_role(name: str, block: str, seed: int) -> str:
    """Match the nested 10% holdout and 80/10/10 development proportions in expectation."""
    key = orjson.dumps([seed, name, block])
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 100
    if bucket < 72:
        return "train"
    if bucket < 81:
        return "validation"
    if bucket < 90:
        return "unused_internal_test"
    return "external_test"


def _pinned_populations(path: Path, blocks: Blocks, seed: int) -> dict[str, Blocks]:
    """Keep prior block and signature folds, including when a corrected name changes block."""
    prior: dict[str, Blocks] = read(path)
    if prior.keys() != set(BENCHMARK_ROLES):
        raise ValueError(f"Expected four unreserved benchmark folds in {path}")
    by_block: dict[str, str] = {}
    by_signature: dict[str, str] = {}
    for role, fold in prior.items():
        for block, ids in fold.items():
            if block in by_block:
                raise ValueError(f"Repeated pinned block in {path}: {block!r}")
            by_block[block] = role
            for sid in ids:
                if sid in by_signature:
                    raise ValueError(f"Repeated pinned signature in {path}: {sid!r}")
                by_signature[sid] = role

    # Keep the prior fold order for sampling. Append new keys independent of input order.
    result: dict[str, Blocks] = {role: {} for role in BENCHMARK_ROLES}
    for block in (*by_block, *sorted(blocks.keys() - by_block.keys())):
        if block not in blocks:
            continue
        ids = blocks[block]
        role = by_block.get(block)
        for sid in ids:
            previous = by_signature.get(sid)
            if previous is None:
                continue
            if role is not None and previous != role:
                raise ValueError(f"{path.stem}: block {block!r} would mix {role} with {previous} at signature {sid!r}")
            role = previous
        result[role or _new_block_role(path.stem, block, seed)][block] = ids
    if not all(result.values()):
        raise ValueError(f"Empty benchmark fold after applying {path}")
    return result


def medline_pair_splits(source: Path, seed: int) -> dict[str, pd.DataFrame]:
    """Read frozen Medline pairs, or split the upstream training CSV once."""

    def pairs(split: str) -> pd.DataFrame:
        # Read the IDs as text so leading zeros and literal NA survive.
        frame = ANDData.maybe_load_dataframe(str(source / f"{split}_pairs.csv"))
        mapped = _map_fixed_pair_labels(cast(pd.DataFrame, frame), f"medline {split}")
        return mapped.set_axis(["signature_id_1", "signature_id_2", "label"], axis=1)

    train = pairs("train")
    if (source / "val_pairs.csv").is_file():
        return {"train": train, "val": pairs("val"), "test": pairs("test")}
    mask = np.random.RandomState(seed).rand(len(train)) < (0.8 / 0.9)
    return {"train": train[mask], "val": train[~mask], "test": pairs("test")}


def prepare_benchmark(
    name: str,
    *,
    source_root: Path,
    output_root: Path,
    fixed_pair_root: Path,
    correction_receipt: Path | None = None,
    correction_root: Path | None = None,
    unknown_filename: str = "restored_unknown_signature_ids_20261009.json",
    seed: int = 1111,
    pair_seed: int = 12455678,
    evaluation_pairs: int = 10000,
    n_jobs: int = 1,
    model_exclusions: ModelExclusions | None = None,
    pinned_identities: Path | None = None,
) -> dict:
    """Prepare accepted raw names, current gold, and nested release splits."""
    validate_unknown_filename(unknown_filename)
    if name == "medline" and model_exclusions is not None:
        raise ValueError("Model exclusions require a cluster-based source")
    root = output_root / "benchmark_source"
    destination = root / name
    if destination.exists():
        raise FileExistsError(destination)
    source = source_root / name
    unknown_ids = (
        load_unknown_signatures({"clusters": source / f"{name}_clusters.json"}, filename=unknown_filename).ids
        if name != "medline"
        else frozenset()
    )
    destination.mkdir(parents=True)
    signature_path = source / f"{name}_signatures.json"
    signatures = read(signature_path)
    report: dict = {"source_signatures_sha256": sha256_file(signature_path), "signature_count": len(signatures)}
    rows = []
    scalar_emails = 0
    for sid, signature in signatures.items():
        if signature.get("repeat_of") is not None or signature.get("author_provenance") == "AUTHOR_NOT_ON_LIST":
            raise ValueError(f"{name}: resolve repeated or unplaced signature {sid!r} in the master before intake")
        info = signature["author_info"]
        rows.append(
            {"signature_id": sid, "first": info.get("first"), "middle": info.get("middle"), "last": info.get("last")}
        )
        emails = info.get("emails", [])
        info["email"] = emails[0] if len(emails) == 1 else None
        scalar_emails += info["email"] is not None
    joined, names_report = join_canonical_benchmark_names(signatures, rows)
    signatures = {sid: joined[sid] for sid in signatures}
    write(destination / f"{name}_signatures.json", signatures)
    write(output_root / "canonical_names" / f"{name}.json", rows)
    report["canonical_names"] = names_report
    report["name_row_provenance"] = "Accepted upstream source fields; the runtime owns canonicalization."
    report["scalar_email_count"] = scalar_emails
    report["source_signature_order_preserved"] = True
    if name == "medline":
        for split, pairs in medline_pair_splits(fixed_pair_root / name, seed).items():
            with (destination / f"{split}_pairs.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(("signature_id_1", "signature_id_2", "label"))
                writer.writerows(pairs.itertuples(index=False, name=None))
            if split == "test":
                write(output_root / "heldout" / name / "test_pairs.json", pairs.to_dict(orient="records"))
        report["fixed_pair_label_source"] = "s2and/data-backup/medline"
    else:
        original_path = source / f"{name}_clusters.json"
        clusters = read(original_path)
        old_members = members(clusters)
        sidecar = source / unknown_filename
        unknown = set(unknown_ids)
        if not unknown <= signatures.keys():
            raise ValueError(f"Unknown IDs are absent from source signatures: {name}")
        report["source_clusters_sha256"] = sha256_file(original_path)
        receipt = read(correction_receipt)["datasets"].get(name) if correction_receipt is not None else None
        if receipt is not None:
            if correction_root is None:
                raise ValueError("A correction receipt requires a correction root")
            staged_path = correction_root / name / original_path.name
            if report["source_clusters_sha256"] != receipt["before_sha256"]:
                raise ValueError(f"Correction baseline drift: {name}")
            if sha256_file(staged_path) != receipt["staged_sha256"]:
                raise ValueError(f"Correction output drift: {name}")
            staged = read(staged_path)
            assigned = members(staged)
            missing = set(old_members) - assigned.keys()
            if missing != set(receipt["unlabeled_ids"]):
                raise ValueError(f"Unexpected correction exclusions: {name}")
            for sid in sorted(missing):
                cid = old_members[sid]
                if cid not in staged:
                    staged[cid] = {**copy.deepcopy(clusters[cid]), "signature_ids": []}
                staged[cid]["signature_ids"].append(sid)
            unknown.update(missing)
            clusters = staged
            report["review_overlay"] = {
                "rows": receipt["rows"],
                "moved": receipt["moved"],
                "new_unknown": len(missing),
                "sha256": sha256_file(staged_path),
            }
            current = members(clusters)
            if set(current) != set(old_members):
                raise ValueError(f"Correction membership coverage drift: {name}")
            if any(current[sid] != cid for sid, cid in assigned.items()):
                raise ValueError(f"Correction membership changed: {name}")
        if set(members(clusters)) != set(signatures):
            raise ValueError(f"Signature/cluster identity mismatch: {name}")
        write(destination / original_path.name, clusters)
        write(destination / sidecar.name, sorted(unknown))
        report["unknown_count"] = len(unknown)
        dataset = dataset_for_split(name, signatures, clusters, seed=seed, n_jobs=n_jobs)
        if pinned_identities is None:
            outer_train, outer_val, heldout = dataset.split_cluster_signatures()
            development_ids = {sid for block in (*outer_train.values(), *outer_val.values()) for sid in block}
        else:
            path = pinned_identities / f"{name}.json"
            populations = _pinned_populations(path, dataset.get_blocks(), seed)
            report["pinned_identities_sha256"] = sha256_file(path)
            heldout = populations["external_test"]
            development_ids = {sid for role in BENCHMARK_ROLES[:3] for ids in populations[role].values() for sid in ids}
        heldout_ids = {sid for block in heldout.values() for sid in block}
        if development_ids & heldout_ids or development_ids | heldout_ids != set(signatures):
            raise ValueError(f"Population overlap or loss: {name}")
        reserved_ids: set[str] = set()
        if model_exclusions is not None:
            excluded, exclusion_report = reserve_model_scope(
                name, signatures, clusters, dataset.get_blocks(), unknown, model_exclusions
            )
            reserved_ids = development_ids & excluded
            development_ids -= reserved_ids
            report["model_exclusions"] = {
                **exclusion_report,
                "excluded_development_signatures": len(reserved_ids),
                "scope_in_external_test_signatures": len(heldout_ids & excluded),
            }
        if pinned_identities is None:
            model_signatures = {sid: row for sid, row in signatures.items() if sid in development_ids}
            model_clusters = subset_clusters(clusters, development_ids)
            model_dataset = dataset_for_split(name, model_signatures, model_clusters, seed=seed, n_jobs=n_jobs)
            model_train, model_val, model_unused = model_dataset.split_cluster_signatures()
            populations = {
                "train": model_train,
                "validation": model_val,
                "unused_internal_test": model_unused,
                "external_test": heldout,
            }
        elif reserved_ids:
            for role in BENCHMARK_ROLES[:3]:
                populations[role] = {
                    block: kept
                    for block, ids in populations[role].items()
                    if (kept := [sid for sid in ids if sid not in reserved_ids])
                }
        if model_exclusions is not None:
            populations["reserved_incremental"] = dataset.group_signature_helper(
                [sid for sid in signatures if sid in reserved_ids]
            )
        if development_ids & heldout_ids or development_ids | heldout_ids | reserved_ids != set(signatures):
            raise ValueError(f"Population overlap or loss: {name}")
        write(output_root / "populations" / "identities" / f"{name}.json", populations)
        if reserved_ids:
            write(output_root / "excluded" / f"{name}.json", sorted(reserved_ids))
        heldout_directory = output_root / "heldout" / name
        write(heldout_directory / "test_blocks.json", heldout)
        dataset.random_seed = pair_seed
        dataset.test_pairs_size = evaluation_pairs
        known_heldout = {block: [sid for sid in ids if sid not in unknown] for block, ids in heldout.items()}
        known_heldout = {block: ids for block, ids in known_heldout.items() if ids}
        test_pairs = dataset.pair_sampling(evaluation_pairs, known_heldout)
        write(
            heldout_directory / "test_pairs.json",
            [
                {"signature_id_1": left, "signature_id_2": right, "label": int(label)}
                for left, right, label in test_pairs
            ],
        )
        report["populations"] = {
            split: {"blocks": len(blocks), "signatures": sum(map(len, blocks.values()))}
            for split, blocks in populations.items()
        }
        report["external_test_pairs"] = len(test_pairs)
        report["external_pair_labels"] = {str(label): sum(row[2] == label for row in test_pairs) for label in (0, 1)}
    for filename in (f"{name}_papers.json", f"{name}_specter2.pkl"):
        shutil.copyfile(source / filename, destination / filename)
    added_signatures = source / f"{name}_added_signatures.json"
    if added_signatures.is_file():
        shutil.copyfile(added_signatures, destination / added_signatures.name)
    write(destination / "preparation_report.json", report)
    print(name, json.dumps(report.get("populations", {})), flush=True)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Run one bounded pairwise data preparation stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    benchmark = stages.add_parser("benchmarks", help="Prepare raw names, corrected gold, and release splits")
    for option in ("source-root", "fixed-pair-root", "output"):
        benchmark.add_argument(f"--{option}", type=Path, required=True)
    benchmark.add_argument("--correction-receipt", type=Path)
    benchmark.add_argument("--correction-root", type=Path)
    benchmark.add_argument("--evaluation-pairs", type=int, default=10000)
    benchmark.add_argument(
        "--pinned-identities",
        type=Path,
        help="Prior populations/identities directory. Preserve benchmark folds and assign only new blocks.",
    )
    benchmark.add_argument(
        "--model-exclusions",
        type=Path,
        help="Dataset-keyed JSON with reserved block, gold author, and query paper IDs; preserve the outer test split.",
    )
    augmentation = stages.add_parser("augmentation", help="Create fresh omissions and vector refresh inputs")
    for option in ("prepared-root", "output"):
        augmentation.add_argument(f"--{option}", type=Path, required=True)
    augmentation.add_argument("--legacy-root", type=Path, help="Reuse explicitly supplied cached translations")
    for option, default in (
        ("train-candidates", 100000),
        ("train-pool-cap", 25000),
        ("evaluation-candidates", 10000),
        ("train-positive-cap", 10000),
        ("evaluation-positive-cap", 1000),
    ):
        augmentation.add_argument(f"--{option}", type=int, default=default)
    augmentation.add_argument("--negative-multiplier", type=float, default=1.5)
    augmentation.add_argument("--omission-rate", type=float, default=0.5)
    finalize = stages.add_parser("finalize", help="Attach vectors and verify labels and populations")
    finalize.add_argument("--root", type=Path, required=True)
    finalize.add_argument("--prepared-root", type=Path, required=True)
    finalize.add_argument("--encode", action="store_true", help="Use a local SPECTER2 model for changed text")
    finalize.add_argument("--models-root", type=Path)
    finalize.add_argument("--batch-size", type=int, default=16)
    finalize.add_argument("--device", default="cuda")
    from scripts.pairwise._pairwise_plan import write_model_plan

    plan = stages.add_parser("plan", help="Write a model plan against the final gated Arrow datasets")
    plan.add_argument("--work-root", type=Path, required=True)
    plan.add_argument("--prepared-root", type=Path, help="Gated source root. Defaults to --work-root.")
    plan.add_argument("--fixed-pair-root", type=Path, help="Current fixed pairs for augmentation-only MEDLINE.")
    plan.add_argument("--release-version", required=True)
    plan.add_argument("--datasets", nargs="+", choices=DATASETS, help="Default: all gated benchmarks.")
    plan.add_argument("--n-jobs", type=int, default=1)
    for stage in (benchmark, augmentation, finalize):
        stage.add_argument("--datasets", nargs="+", default=DATASETS)
        stage.add_argument(
            "--unknown-filename", type=validate_unknown_filename, default="restored_unknown_signature_ids_20261009.json"
        )
        stage.add_argument("--n-jobs", type=int, default=1)
    for stage in (benchmark, augmentation):
        stage.add_argument("--seed", type=int, default=1111)
        stage.add_argument("--pair-seed", type=int, default=12455678)
    args = parser.parse_args(argv)
    if args.n_jobs < 1:
        parser.error("--n-jobs must be positive")
    os.environ["OMP_NUM_THREADS"] = str(args.n_jobs)
    import pyarrow as pa
    from threadpoolctl import threadpool_limits

    from scripts.pairwise._pairwise_augmentation import build_augmentation, finalize_augmentation

    pa.set_cpu_count(args.n_jobs)
    pa.set_io_thread_count(args.n_jobs)
    options = vars(args).copy()
    options.pop("stage")
    if options["datasets"] is not None:
        options["datasets"] = tuple(options["datasets"])
    with threadpool_limits(limits=args.n_jobs):
        if args.stage == "benchmarks":
            options["output_root"] = options.pop("output")
            datasets = options.pop("datasets")
            exclusion_path = options.pop("model_exclusions")
            exclusions = load_model_exclusions(exclusion_path) if exclusion_path is not None else {}
            if missing := exclusions.keys() - set(datasets):
                parser.error(f"Model exclusion datasets require --datasets: {sorted(missing)}")
            report = {"seed": args.seed, "pair_seed": args.pair_seed, "datasets": {}}
            if exclusion_path is not None:
                report["model_exclusions"] = {"path": str(exclusion_path), "sha256": sha256_file(exclusion_path)}
            for name in datasets:
                report["datasets"][name] = prepare_benchmark(name, model_exclusions=exclusions.get(name), **options)
                write(args.output / "population_summary.json", report)
        elif args.stage == "augmentation":
            options.pop("n_jobs")
            if not 0 <= args.omission_rate <= 1 or args.negative_multiplier <= 0:
                parser.error("Require 0 <= --omission-rate <= 1 and positive --negative-multiplier")
            for option in (
                "train_candidates",
                "train_pool_cap",
                "evaluation_candidates",
                "train_positive_cap",
                "evaluation_positive_cap",
            ):
                if options[option] < 1:
                    parser.error(f"--{option.replace('_', '-')} must be positive")
            report = build_augmentation(**options)
        elif args.stage == "plan":
            options.pop("n_jobs")
            report = write_model_plan(**options)
        else:
            encode = options.pop("encode")
            models_root = options.pop("models_root")
            batch_size = options.pop("batch_size")
            device = options.pop("device")
            options.pop("n_jobs")
            if encode:
                if models_root is None:
                    parser.error("--encode requires --models-root")
                from scripts.pairwise._pairwise_embeddings import encode_refresh

                encode_refresh(
                    root=args.root / "embedding_refresh",
                    models_root=models_root,
                    batch_size=batch_size,
                    device=device,
                    n_jobs=args.n_jobs,
                )
            report = finalize_augmentation(**options)
    print(json.dumps(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
