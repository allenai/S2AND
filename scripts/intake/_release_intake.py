"""Build a private release candidate with the existing intake and role machinery."""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from s2and._atomic_io import replace_json, write_fresh_json
from s2and._sha256 import sha256_file
from scripts.common.arrow_roots import fit_work_path, generic_dataset_manifests, read_json_object
from scripts.common.block_roles import load_block_roles, normalize_block_key
from scripts.common.identity_ledger import FREEZE_SHA256_FIELD, SNAPSHOT_BINDING, IdentityLedger, load_identity_ledger
from scripts.common.plan_datasets import permission_digests
from scripts.intake import assign_block_roles
from scripts.intake._release_cases import attach_cases, coverage_markdown, gather_cases, reviewed_errors
from scripts.intake._release_export import (
    ARRIVALS,
    ATHENA,
    PERMISSIONS,
    RECEIPT,
    Export,
    check_arrival_schema,
    checked_permissions,
    recheck_paper_ids,
)
from scripts.intake.build_freeze_input import _read_origins, _source_splits, _write_freeze_input
from scripts.intake.build_identity_evidence import build_identity_evidence
from scripts.intake.check_v14_training_overlap import check_training_overlap
from scripts.intake.convert_to_arrow import benchmark_dataset_sources, convert_runtime_dataset_to_arrow
from scripts.intake.gate_prepared_benchmarks import gate_prepared_benchmarks
from scripts.intake.requests_to_datasets import convert_requests
from scripts.linker.replay import _arrival_requests, _production_seeds
from scripts.pairwise import prepare_pairwise_inputs
from scripts.pairwise._pairwise_plan import write_model_plan


def pin_conflicts(labels: Path, pins: dict[str, str]) -> list[str]:
    """Check only split metadata before downloading or opening any requests."""
    splits = _source_splits(
        labels / "gold_orcid/v2/blocks.parquet", {normalize_block_key(k) for k in pins}, require_all=False
    )
    return sorted(
        k
        for k, role in pins.items()
        if splits.get(normalize_block_key(k)) != ("holdout" if role == "final_test" else "development")
    )


def prepare_pairwise(
    labels: Path, work: Path, allowed: frozenset[str], abstracts: frozenset[str], release: str
) -> None:
    """Use the pinned folds, fixed MEDLINE labels and accepted augmentation."""
    source = labels / "benchmarks"
    datasets = sorted(path.stem for path in (labels / "folds").glob("*.json"))
    if not datasets or not set(datasets) <= set(prepare_pairwise_inputs.DATASETS):
        raise ValueError("Expected pinned benchmark folds")
    with tempfile.TemporaryDirectory(dir=work.parent) as tmp:
        staging = Path(tmp)
        prepared, gated = staging / "prepared", staging / "gated"
        prepare_pairwise_inputs.main(
            [
                "benchmarks",
                "--source-root",
                str(source),
                "--fixed-pair-root",
                str(source),
                "--pinned-identities",
                str(labels / "folds"),
                "--output",
                str(prepared),
                "--datasets",
                *datasets,
                "--seed",
                "1111",
                "--pair-seed",
                "12455678",
                "--n-jobs",
                "1",
            ]
        )
        shutil.copytree(labels / "augmentation", prepared / "augmented")
        paper_list, abstract_list = staging / "papers.txt", staging / "abstracts.txt"
        paper_list.write_text("\n".join(sorted(allowed)), encoding="utf-8")
        abstract_list.write_text("\n".join(sorted(abstracts)), encoding="utf-8")
        gate_prepared_benchmarks(prepared, gated, allowed_papers=paper_list, abstract_allowed_papers=abstract_list)
        for name in [*datasets, "augmented"]:
            root = work / ("pairwise" if name == "augmented" else "benchmarks")
            src = gated if name == "augmented" else gated / "benchmark_source"
            convert_runtime_dataset_to_arrow(
                sources=benchmark_dataset_sources(src, name),
                output_dir=root / name,
                root_manifest_dir=root,
                name_counts_index_root=work / "name_counts_index",
                n_jobs=1,
                overwrite=False,
                skip_name_counts_index=False,
                redact_emails=True,
            )
        write_model_plan(
            work_root=work, prepared_root=gated, fixed_pair_root=source, release_version=release, datasets=datasets
        )


def check_permissions(work: Path) -> dict[str, str]:
    """Check both the collection and the per-block receipts the public writer consumes."""
    expected = permission_digests(work / "pairwise/permissions.json")
    requests = work / "linker/requests"
    manifests = generic_dataset_manifests(requests)
    if not manifests:
        raise ValueError("A gated intake needs request datasets")
    for receipt in [requests / SNAPSHOT_BINDING, *(m.parent / "request_source.json" for m in manifests.values())]:
        if permission_digests(receipt) != expected:
            raise ValueError("Benchmark and linker intake require exactly the same release permissions")
    return expected


def _freeze(
    linker: Path, policy: Path, gold: Path, pins: dict[str, str], prior: Path | None, *, append: bool
) -> tuple[IdentityLedger, dict[str, Any]]:
    """Freeze an unpublished generation, preserving roles through an expanded permission query."""
    # Role tables use normalized keys. Compare pins in the same form as pin_conflicts.
    pins = {normalize_block_key(k): role for k, role in pins.items()}
    evidence = linker / "evidence/manifest.json"
    blocks = linker / "blocks.parquet"
    leakage = policy / "leakage-pool.json"
    development: dict[str, set[str]] = {}
    rows = _write_freeze_input(
        evidence,
        gold / "blocks.parquet",
        blocks,
        _read_origins(policy / "surname_origin.csv"),
        development_exposure=development if leakage.is_file() else None,
    )
    assignments = linker / "freeze/assignments.json"
    previous = load_block_roles(prior) if prior else None
    extra = {} if append else dict(pins)
    if previous and not append:
        extra.update(previous.block_to_role)
    fit: set[str] = set()
    if leakage.is_file():
        # Historical fitting blocks may arrive with a later revision. Never move a previous role.
        pool = {normalize_block_key(k) for k in read_json_object(leakage)["development_fit_pins"]}
        # Legacy fitting suggestions cannot override the independent anchor panels.
        reserved = assign_block_roles._anchor_reservations(
            read_json_object(policy / "history.json")["sources"], development
        )
        fit = (pool & {row["block_key"] for row in rows}) - reserved
        if previous:
            fit.difference_update(previous.block_to_role)
    result = assign_block_roles.freeze_identity_roles(
        blocks,
        evidence,
        read_json_object(policy / "targets.json"),
        prior_path=prior if append else None,
        holdout_exclusions=policy / "history.json",
        extra_pins=extra,
        fit_pool_blocks=fit,
        giant_caps=read_json_object(policy / "giant-caps.json"),
    )
    if prior and previous and not append:
        # All request receipts and evidence were rebuilt against a larger decision table.
        # Preserve the prior mining reserve as in a normal evidence append.
        old = read_json_object(prior)
        if set(old["excluded_blocks"]) & result["block_to_role"].keys():
            raise ValueError("An excluded block was reassigned during re-intake")
        result["pairwise_validation_blocks"] = assign_block_roles._pairwise_validation_fold(
            {block.block_key: block for block in assign_block_roles.load_blocks(blocks)},
            result["block_to_role"],
            result["pairwise_validation_fraction"],
            result["seed"],
            prior_fit=old["roles"]["fit_pool"],
            prior_validation=previous.pairwise_validation_blocks,
        )
    write_fresh_json(assignments, result, private=True)
    roles = load_block_roles(assignments)
    if any(roles.block_to_role.get(b) != role for b, role in pins.items()):
        raise ValueError("A required role pin was lost")
    if previous:
        if any(roles.block_to_role.get(b) != role for b, role in previous.block_to_role.items()) or (
            roles.pairwise_validation_blocks & previous.block_to_role.keys() != previous.pairwise_validation_blocks
        ):
            raise ValueError("A prior assignment or mining reserve changed during the extension")
    intake = linker / "requests" / SNAPSHOT_BINDING
    replace_json(intake, {**read_json_object(intake), FREEZE_SHA256_FIELD: roles.sha256}, private=True)
    if "final_test" in roles.block_to_role.values():
        overlap = check_training_overlap(assignments, [policy / "training14.parquet"], identity_evidence=evidence)
        if not overlap["passed"]:
            raise ValueError("Sealed identities, signatures or paper positions overlap 1.4 training")
        write_fresh_json(linker.parent.parent / "private/overlap.json", overlap, private=True)
    with assignments.with_suffix(".csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["block_key", "role"])
        writer.writerows(roles.block_to_role.items())
    return load_identity_ledger(evidence, roles), result


def _arrivals(export: Export, raw: Path, private: Path, ledger: IdentityLedger) -> dict[str, Any]:
    """Separate roles and check production seed membership and timing, without making predictions."""
    bundles = export.requests(raw, "incr")
    since, until = (datetime.fromisoformat(export.receipt[k]) for k in ("since", "until"))
    report = {}
    source = pq.ParquetFile(raw / ARRIVALS)
    for role in ("gate_thresh", "dev_test", "final_test"):
        if role not in ledger.roles.block_to_role.values():
            continue
        blocks = ledger.role_blocks(role)
        folder = private / role
        inc = folder / "incr"
        inc.mkdir(parents=True)
        arrivals = folder / ARRIVALS
        with pq.ParquetWriter(arrivals, source.schema_arrow) as writer:
            names = pa.array(blocks, type=source.schema_arrow.field("cluster_block_key").type)
            for batch in source.iter_batches(use_threads=False):
                keys = [normalize_block_key(name) for name in batch.column("cluster_block_key").to_pylist()]
                subset = batch.filter(
                    pc.call_function("is_in", [pa.array(keys, type=names.type)], options=pc.SetLookupOptions(names))
                )
                if subset.num_rows:
                    writer.write_batch(subset)
        stats: Counter[str] = Counter()
        for block in blocks:
            if (bundle := bundles.get(block.replace(" ", "_"))) is None:
                raise ValueError(f"Missing incremental request for {role} block {block!r}")
            (inc / bundle.name).hardlink_to(bundle)
            view = ledger.for_block(block)
            eligible = {sid for sid in view.rows if view.eligibility(sid).fit_ok}
            queries, counts = _arrival_requests(
                arrivals,
                block,
                view.rows,
                eligible,
                since,
                len(view.rows),
                until=until,
                allow_quiet=role != "gate_thresh",
            )
            seeds = _production_seeds(bundle, block, view.rows, queries)
            if counts["missing_inserted"] or not seeds:
                raise ValueError(f"Incomplete insertion dates or no prior production seeds in {block!r}")
            stats.update(blocks=1, quiet=int(counts["quiet"]), dated_queries=len(queries), seeds=len(seeds))
        report[role] = dict(stats)
    return report


def prepare_snapshot(
    labels: Path,
    generation: Path,
    export: Export,
    previous: Path | None,
    *,
    raw: Path,
    data_only: bool,
    permission_parent: Path | None,
) -> dict[str, Any]:
    """Build an isolated private intake. New snapshots never import prior predictions."""
    policy = generation / "policy"
    settings = read_json_object(policy / "intake.json")
    pins = read_json_object(policy / "pins.json")
    prior = previous / "work/linker/freeze/assignments.json" if previous else None
    allocating_final = not data_only and (
        read_json_object(policy / "targets.json").get("final_test", 0)
        or "final_test" in pins.values()
        or (prior and read_json_object(prior)["roles"]["final_test"])
    )
    if allocating_final and (
        settings.get("reviewed_history_sha256") != sha256_file(policy / "history.json")
        or not read_json_object(policy / "history.json")["promotion_blocks"]
    ):
        raise ValueError("Independent allocation requires reviewed exposure history and a separate promotion reserve")
    check_arrival_schema(raw / ARRIVALS)
    recheck = recheck_paper_ids(policy)
    allowed, abstracts = checked_permissions(
        export,
        raw,
        labels,
        minimum_snapshot=date.fromisoformat(settings["minimum_s2ag_snapshot"]),
        previous=permission_parent,
        recheck=recheck,
    )
    private = generation / "private"
    private.mkdir()
    work = generation / "work"
    linker = work / "linker"
    requests = linker / "requests"
    index = work / "name_counts_index"
    shutil.copytree(raw / "name_counts_index", index)
    append = False
    if previous:
        old_receipt = read_json_object(previous / "inputs" / RECEIPT)
        append = old_receipt["files"][PERMISSIONS] == export.files[PERMISSIONS] and old_receipt != export.receipt
    if previous and append:
        # Copy mutable intake files separately. The previous generation stays immutable on failure.
        old = previous / "work/linker"
        for src, target in [
            (old / "requests", requests),
            (old / "evidence", linker / "evidence"),
            (fit_work_path(old / "requests"), fit_work_path(requests)),
        ]:
            shutil.copytree(src, target)
    converted = convert_requests(
        list(export.requests(raw, "full").values()),
        requests,
        index,
        allowed_papers=allowed,
        abstract_allowed_papers=abstracts,
    )
    prepare_pairwise(labels, work, allowed, abstracts, settings["release"])
    full = {normalize_block_key(k) for k in export.requests(raw, "full")}
    incremental = {normalize_block_key(k) for k in export.requests(raw, "incr")}
    common = {
        "request_blocks": len(converted),
        "missing_incremental": len(full - incremental),
        "missing_pins": sorted(k for k in pins if normalize_block_key(k) not in full),
        "permission_sha256": check_permissions(work),
        "s2ag_snapshot": read_json_object(raw / ATHENA)["s2ag_snapshot"],
    }
    gathering = private / "gathering"
    gathered = gather_cases(labels, requests, policy, gathering)
    write_fresh_json(gathering / "coverage.json", gathered, private=True)
    (gathering / "coverage.md").write_text(coverage_markdown(gathered), encoding="utf-8")
    common["gathered"] = gathered["attached"]
    common["gathering_blocks"] = len(gathered["blocks"])
    if recheck:
        # A restored permission is a prompt to reconcile the record, vector and fold.
        write_fresh_json(
            private / "benchmark-recheck.json",
            {"now_in_s2ag": sorted(recheck & allowed), "denied": sorted(recheck - allowed)},
            private=True,
        )
        common["benchmark_recheck_matches"] = len(recheck & allowed)
    if data_only:
        # Validate the augmentation and surviving folds, but leave no training entry point.
        (work / "pairwise/model_plan.json").rename(work / "pairwise/validated-inputs.json")
        return common
    reviews, counts = reviewed_errors(requests, json.loads((policy / "reviewed.json").read_bytes()))
    gold = labels / "gold_orcid/v2"
    evidence = build_identity_evidence(
        requests, gold / "labels.parquet", linker / "evidence", reviewed_errors=reviews, append=append
    )
    if evidence["excluded_blocks"]:
        raise ValueError(f"Resolve rejected Gold joins before activation: {evidence['excluded_blocks']}")
    ledger, freeze = _freeze(linker, policy, gold, pins, prior, append=append)
    arrivals = _arrivals(export, raw, private, ledger)
    coverage = attach_cases(labels / "judgments", ledger, private)
    write_fresh_json(private / "coverage.json", {**coverage, "arrivals": arrivals, "reviewed": counts}, private=True)
    (private / "coverage.md").write_text(coverage_markdown(coverage), encoding="utf-8")
    return {
        **common,
        "roles": {role: len(blocks) for role, blocks in freeze["roles"].items()},
        "shortfalls": freeze["shortfalls"],
        "missing_strata": freeze["stratum_shortfalls"],
        "arrivals": arrivals,
        "attached": coverage["attached"],
        "missing_blocks_by_source": coverage["missing_blocks_by_source"],
        "reviewed": counts,
    }
