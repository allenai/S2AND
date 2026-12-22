"""Replay one frozen evaluation role or construct natural and simulated cutoff questions."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from collections import Counter
from collections.abc import Collection, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

from s2and._atomic_io import rename_with_retry, write_fresh_json
from s2and._sha256 import sha256_file
from s2and.arrow_inputs import ArrowDataset
from s2and.arrow_tables import read_cluster_seeds_arrow
from s2and.consts import normalize_paper_year
from s2and.incremental_linking.contracts import canonical_json_digest
from s2and.production_model import load_production_model
from scripts.common.arrow_roots import read_json_object
from scripts.common.block_roles import load_block_roles, normalize_block_key
from scripts.common.bundle_hashes import SHIPPED_MANIFEST_SHA256
from scripts.common.identity_ledger import IdentityLedger, MentionEvidence, load_identity_ledger
from scripts.common.orcid_free_arrow import read_blocks, write_orcid_free_dataset
from scripts.common.release_evidence import require_clear
from scripts.common.stage0_invariants import PROVISIONAL_CUTOFFS_MARKER
from scripts.intake.prepare_identity_labels import canonical_gold_block_filter
from scripts.intake.requests_to_datasets import REQUEST_SUFFIX, extract_request_tables, request_dataset_name
from scripts.linker import _predict


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _arrival_requests(
    arrivals: Path,
    block: str,
    mentions: Mapping[str, MentionEvidence],
    eligible: Collection[str],
    cutoff: datetime,
    count: int,
    *,
    until: datetime | None = None,
    allow_quiet: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    required = ["cluster_block_key", "corpus_paper_id", "position", "inserted", "updated", "clusterer"]
    source = ds.dataset(arrivals, format="parquet")
    if missing := set(required) - set(source.schema.names):
        raise ValueError(f"Arrival table is missing columns: {sorted(missing)}")
    if not pa.types.is_timestamp(source.schema.field("inserted").type):
        raise ValueError("The arrival table inserted column must be a timestamp")
    paper_type = source.schema.field("corpus_paper_id").type
    position_type = source.schema.field("position").type
    if not (
        pa.types.is_integer(paper_type) or pa.types.is_string(paper_type) or pa.types.is_large_string(paper_type)
    ) or not pa.types.is_integer(position_type):
        raise ValueError(f"Invalid arrival key types in {block!r}: {paper_type}, {position_type}")
    by_position = {}
    for batch in source.to_batches(columns=required, filter=canonical_gold_block_filter("cluster_block_key", {block})):
        for row in batch.to_pylist():
            if normalize_block_key(row["cluster_block_key"]) != block:
                continue
            paper_id = str(row["corpus_paper_id"])
            key = paper_id, row["position"]
            if re.fullmatch(r"0|[1-9][0-9]*", paper_id) is None or key[1] is None or key[1] < 0 or key in by_position:
                raise ValueError(f"Invalid or duplicate arrival key in {block!r}: {key!r}")
            by_position[key] = (row["inserted"], row["clusterer"])
    candidates = []
    missing_timestamp = before_cutoff = after_window = ineligible = 0
    for sid, mention in mentions.items():
        key = mention["corpus_paper_id"], mention["position"]
        inserted, clusterer = by_position.get(key, (None, None))
        if inserted is None:
            missing_timestamp += 1
        elif _utc(inserted) < cutoff:
            before_cutoff += 1
        elif until is not None and _utc(inserted) >= until:
            after_window += 1
        elif sid not in eligible:
            ineligible += 1
        else:
            candidates.append((_utc(inserted), sid, clusterer))
    selected = sorted(candidates, key=lambda row: (row[0], row[1]), reverse=True)[:count]
    # Every mention needs a known out-of-window timestamp to prove a block was quiet.
    # Missing exports and windows emptied by identity exclusions cannot establish this.
    quiet = bool(mentions) and before_cutoff + after_window == len(mentions)
    if not selected and not (allow_quiet and quiet):
        raise ValueError(f"No eligible arrival requests for {block!r} since {cutoff.isoformat()}")
    stats = {
        "quiet": quiet,
        "eligible_arrivals": len(candidates),
        "missing_inserted": missing_timestamp,
        "inserted_after_window": after_window,
        "inserted_before_since": before_cutoff,
        "ineligible_after_since": ineligible,
        "inserted_min": selected[-1][0].isoformat() if selected else None,
        "inserted_max": selected[0][0].isoformat() if selected else None,
        "clusterer_counts": dict(Counter(row[2] or "unknown" for row in selected)),
    }
    return [sid for _, sid, _ in selected], stats


def _production_seeds(
    bundle: Path, block: str, mentions: Mapping[str, MentionEvidence], queries: Collection[str]
) -> dict[str, str]:
    with tempfile.TemporaryDirectory() as tmp:
        tables = extract_request_tables(bundle, Path(tmp), ("signatures", "cluster_seeds"))
        components = read_cluster_seeds_arrow(Path(tables["cluster_seeds"]))
        incremental = {}
        # A mapped table can outlive this block and stop Windows from deleting the temporary files.
        with pa.OSFile(tables["signatures"], "rb") as source:
            reader = ipc.open_file(source)
            for index in range(reader.num_record_batches):
                rows = reader.get_batch(index).select(["signature_id", "paper_id", "author_position", "author_block"])
                for row in rows.to_pylist():
                    sid = row["signature_id"]
                    if normalize_block_key(row["author_block"]) != block or sid in incremental:
                        raise ValueError(f"Invalid incremental bundle signature for {block!r}: {sid!r}")
                    incremental[sid] = (row["paper_id"], row["author_position"])
    if components.keys() - incremental.keys() or any(
        incremental.get(sid) != (mention["corpus_paper_id"], mention["position"]) for sid, mention in mentions.items()
    ):
        raise ValueError(f"Incremental bundle does not cover the snapshot signatures for {block!r}")
    excluded = set(queries)
    return {sid: component for sid, component in components.items() if sid in mentions and sid not in excluded}


def _publication_split(
    arrow: ArrowDataset, mentions: Mapping[str, MentionEvidence], years: int, *, max_year: int
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Reserve whole publication years through the frozen snapshot year."""
    with arrow.use() as lease, lease.open_file("papers") as infile, pa.PythonFile(infile, mode="r") as stream:
        table = ipc.open_file(stream).read_all()
        dated = {
            row["paper_id"]: normalize_paper_year(row["year"]) for row in table.select(["paper_id", "year"]).to_pylist()
        }
    by_id = {sid: dated[m["corpus_paper_id"]] for sid, m in mentions.items()}
    available = sorted({year for year in by_id.values() if year is not None and year <= max_year})
    if not 0 < years < len(available):
        raise ValueError("Whole-year replay needs both older seed papers and newer query papers")
    recent = available[-years:]
    older = sorted(sid for sid, year in by_id.items() if year is not None and year < recent[0])
    queries = sorted(sid for sid, year in by_id.items() if year in recent)
    undated = sum(year is None for year in by_id.values())
    return (
        older,
        queries,
        {
            "held_out_years": recent,
            "undated": undated,
            "future_dated": len(by_id) - len(queries) - len(older) - undated,
        },
    )


def _incremental_view_counts(
    rows: list[dict[str, Any]],
    seeds: dict[str, str],
    scored_gold: dict[str, str],
) -> dict[str, dict[str, int]]:
    """Summarize link rate, new profiles, and Gold link precision/recall per query view."""
    seed_orcids = {scored_gold[s] for s in seeds if s in scored_gold}
    counts: dict[str, dict[str, int]] = {}
    for view in ("overall", "full", "initial_only"):
        counts[view] = {
            "queries": 0,
            "linked": 0,
            "new_profile": 0,
            "gold_queries": 0,
            "gold_linkable": 0,
            "gold_correct_links": 0,
            "gold_false_links": 0,
            "gold_missed_links": 0,
        }
    for row in rows:
        q_view = row["query_view"]
        action = row["final_action"]
        sid = row["query_signature_id"]
        q_orcid = scored_gold.get(sid)
        linkable = q_orcid is not None and q_orcid in seed_orcids
        target_sids = row.get("target_signature_ids") or []
        target_orcids = {scored_gold[s] for s in target_sids if s in scored_gold} if action == "link" else set()
        for bucket in ("overall", q_view):
            if bucket not in counts:
                continue
            entry = counts[bucket]
            entry["queries"] += 1
            if action == "link":
                entry["linked"] += 1
            else:
                entry["new_profile"] += 1
            if q_orcid is not None:
                entry["gold_queries"] += 1
                if linkable:
                    entry["gold_linkable"] += 1
                if action == "link":
                    if q_orcid in target_orcids:
                        entry["gold_correct_links"] += 1
                    elif target_orcids:
                        entry["gold_false_links"] += 1
                elif linkable:
                    entry["gold_missed_links"] += 1
    return counts


def _finalize_incremental_summary(counts: dict[str, dict[str, int]]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for view, entry in counts.items():
        queries = entry["queries"]
        linkable = entry["gold_linkable"]
        judged_links = entry["gold_correct_links"] + entry["gold_false_links"]
        summary[view] = {
            **entry,
            "link_rate": entry["linked"] / queries if queries else None,
            "gold_recall": entry["gold_correct_links"] / linkable if linkable else None,
            "gold_precision": entry["gold_correct_links"] / judged_links if judged_links else None,
        }
    return summary


def _replay_block(
    args: argparse.Namespace,
    model: Any,
    arrow: ArrowDataset,
    hidden: Path,
    output: Path,
    *,
    block: str,
    seeds: dict[str, str],
    queries: list[str],
    full: list[str] | None,
    scored_gold: dict[str, str],
) -> dict[str, Any]:
    if (not queries and full is None) or (queries and not seeds):
        raise ValueError(f"Expected seeds and queries for incremental replay of {block!r}")
    if len(queries) != len(set(queries)) or not seeds.keys().isdisjoint(queries):
        raise ValueError(f"Expected distinct queries disjoint from seeds for {block!r}")
    request: dict[str, Any] = dict(
        block=block,
        seeds=seeds,
        queries=queries,
        full=full,
        threshold=args.batching_threshold,
        total_ram_bytes=args.total_ram_bytes,
        timing_runs=args.timing_runs,
    )
    if args.shipped_python:
        request.update(
            model=str(args.model_path.resolve()),
            n_jobs=args.n_jobs,
            arrow=str(hidden.resolve()),
            output=str(output.resolve()),
        )
        subprocess.run(
            [str(args.shipped_python.absolute()), "-I", str(Path(_predict.__file__).resolve())],
            input=json.dumps(request).encode(),
            check=True,
        )
    else:
        _predict.predict(model, arrow, output, **request)
    (path,) = output.glob("block-*.parquet")
    rows = pq.read_table(
        path, columns=["query_signature_id", "query_view", "exclusion_reason", "final_action", "target_signature_ids"]
    ).to_pylist()
    if sorted(r["query_signature_id"] for r in rows) != sorted(queries):
        raise ValueError(f"Missing or duplicate incremental decisions for {block!r}")
    record = {
        "path": path.name,
        "sha256": sha256_file(path),
        "queries": queries,
        "seed_count": len(seeds),
        "seed_sha256": canonical_json_digest(list(seeds.items())),
        "views": dict(Counter(r["query_view"] for r in rows)),
        "outcomes": dict(Counter(r["exclusion_reason"] or "ordinary" for r in rows)),
        "incremental_counts": _incremental_view_counts(rows, seeds, scored_gold),
    }
    if full is not None:
        record.update(
            assignments_sha256=sha256_file(output / "assignments.parquet"),
            attachments_sha256=sha256_file(output / "attachments" / path.name),
        )
    if args.timing_runs:
        record["timing"] = read_json_object(output / "timing.json")
    return record


def _requests(directory: Path, blocks: list[str]) -> dict[str, Path]:
    paths = {}
    for path in sorted(directory.glob(f"*{REQUEST_SUFFIX}")):
        block = normalize_block_key(request_dataset_name(path))
        if block in paths or block not in blocks:
            raise ValueError(f"Unexpected or duplicate incremental bundle {path}")
        paths[block] = path
    if paths.keys() != set(blocks):
        raise ValueError(f"Missing incremental bundles for {sorted(set(blocks) - paths.keys())}")
    return paths


def replay(args: argparse.Namespace, ledger: IdentityLedger) -> dict[str, Any]:
    """Run one complete frozen role with per-block, input-bound checkpoints."""
    if args.timing_runs < 0 or (args.timing_runs and args.role != "dev_test"):
        raise ValueError("Use extra timing runs only on development requests")
    blocks = ledger.role_blocks(args.role)
    threshold = args.batching_threshold
    if min(args.n_jobs, threshold) < 1 or (args.total_ram_bytes is not None and args.total_ram_bytes < 1):
        raise ValueError("Expected positive thread and batching limits")
    model_sha = sha256_file(args.model_path / "manifest.json")
    if (args.model_path / "SMOKE_MODE_DO_NOT_SHIP.json").exists():
        raise ValueError("Cannot evaluate a smoke model")
    shipped_index = None
    if args.shipped_python:
        if args.role in {"gate_thresh", "eps_cal"} or model_sha != SHIPPED_MANIFEST_SHA256:
            raise ValueError("Use the shipped 1.5 bundle only as the frozen evaluation reference")
        shipped_index = args.model_path.resolve().parent / "name_counts_index"
    if args.role == "eps_cal" and args.recent_years is None:
        raise ValueError("eps_cal incremental screening supports simulated --recent-years replays only")
    if args.role == "gate_thresh":
        if args.calibration is None:
            raise ValueError("Gate requests require the full preliminary or reviewed EPS selection")
        result = read_json_object(args.calibration)
        if (
            result["role"] != "eps_cal"
            or result["screen"]
            or result["model_manifest_sha256"] != model_sha
            or result["batching_threshold"] != threshold
            or any(result.get(k) != v for k, v in ledger.bindings.items())
        ):
            raise ValueError("The gate replay requires calibration of this production model on the frozen ledger")
        eps = result["selected_eps"]
    else:
        if args.role == "final_test" and (
            args.calibration or args.recent_years or (args.model_path / PROVISIONAL_CUTOFFS_MARKER).exists()
        ):
            raise ValueError("Use only natural arrivals with a frozen reviewed model at its own EPS on final_test")
        if args.calibration is not None:
            result = read_json_object(args.calibration)
            if (
                result["role"] != "eps_cal"
                or result["model_manifest_sha256"] != model_sha
                or result["batching_threshold"] != threshold
                or any(result.get(k) != v for k, v in ledger.bindings.items())
            ):
                raise ValueError("The replay calibration must match this production model and frozen ledger")
            eps = result["selected_eps"]
        else:
            eps = read_json_object(args.model_path / "clusterer.json")["cluster_model"]["eps"]
    binding = {
        **ledger.bindings,
        "role": args.role,
        "eps": eps,
        "model_manifest_sha256": model_sha,
        "calibration_sha256": sha256_file(args.calibration) if args.calibration else None,
        "provisional_cutoffs": (args.model_path / PROVISIONAL_CUTOFFS_MARKER).exists(),
        "orcid_hidden": True,
        "batching_threshold": threshold,
        "feature_contract_version": read_json_object(args.model_path / "manifest.json")["feature_contract_version"],
        "index_sha256": sha256_file(shipped_index / "manifest.json")
        if shipped_index
        else ledger.evidence.name_counts_index_sha256,
    }
    if args.timing_runs:
        binding["timing"] = {"runs": args.timing_runs, "n_jobs": args.n_jobs, "total_ram_bytes": args.total_ram_bytes}
    if args.role == "final_test":
        # Check the prior decision before opening even the reference arm's sealed requests.
        if args.development is None:
            raise ValueError("Final replay requires --development from the completed rehearsal")
        approved = require_clear(
            args.development, "dev_test", None if args.shipped_python else model_sha, ledger.bindings
        )
        if approved["batching_threshold"] != threshold:
            raise ValueError("The final and development batching thresholds must match")
        binding["development_sha256"] = sha256_file(args.development)
    elif args.development:
        raise ValueError("Only final replay consumes a development decision")
    requests = {}
    if args.recent_years is not None:
        if args.recent_years < 1 or any((args.arrivals, args.since, args.until, args.requests_per_block)):
            raise ValueError("Use a positive whole-year holdout separately from natural requests")
        if normalize_paper_year(args.max_year) is None:
            raise ValueError("Freeze the snapshot publication-year ceiling with --max-year")
        binding.update(kind="simulated", recent_years=args.recent_years, max_year=args.max_year)
    else:
        if args.max_year is not None:
            raise ValueError("--max-year applies only to a simulated --recent-years replay")
        if not (
            args.arrivals and args.since and args.until and args.requests_per_block and args.requests_per_block > 0
        ):
            raise ValueError("Natural requests need arrivals, UTC start and end, and a positive count")
        if _utc(args.since) >= _utc(args.until):
            raise ValueError("The inclusive arrival start must precede the exclusive end")
        requests = _requests(args.incremental_requests, blocks)
        binding.update(
            kind="natural",
            since=_utc(args.since).isoformat(),
            until=_utc(args.until).isoformat(),
            requests_per_block=args.requests_per_block,
            arrivals_sha256=sha256_file(args.arrivals),
        )
    model = None
    if not args.shipped_python:
        model = load_production_model(args.model_path, n_jobs=args.n_jobs)
        model.suppress_orcid = True
        model.cluster_model.eps = eps
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    if (root / "replay.json").exists():
        raise FileExistsError("Replay already complete. Use its saved captures")
    dirs = ledger.evidence.dataset_dirs(blocks)
    records = {}
    for number, block in enumerate(blocks, 1):
        print(f"{args.role} {number}/{len(blocks)} {block}", flush=True)
        name = ledger.evidence.blocks[block]["dataset"]
        target = root / name
        local = {**binding, "block": block, "request_sha256": sha256_file(requests[block]) if requests else None}
        if target.exists():
            # The directory is published atomically. Readers check the individual file digests.
            record = read_json_object(target / "receipt.json")
            if record["binding"] != local:
                raise ValueError(f"Existing checkpoint does not match the requested replay for {block!r}")
        else:
            view = ledger.for_block(block, dataset_dir=dirs[block])
            hidden = write_orcid_free_dataset(dirs[block], root / "masked" / name, name_counts_index=shipped_index)
            with ArrowDataset.open(hidden, require_specter=True, require_name_counts_index=True) as arrow:
                full = None
                if args.role not in {"gate_thresh", "eps_cal"}:
                    request = read_blocks(arrow)
                    if len(request) != 1 or normalize_block_key(next(iter(request))) != block:
                        raise ValueError(f"Unexpected full request for {block!r}")
                    full = next(iter(request.values()))
                    view.require_signatures(full)
                if requests:
                    eligible = {sid for sid in view.rows if view.eligibility(sid).fit_ok}
                    queries, stats = _arrival_requests(
                        args.arrivals,
                        block,
                        view.rows,
                        eligible,
                        _utc(args.since),
                        args.requests_per_block,
                        until=_utc(args.until),
                        allow_quiet=full is not None,
                    )
                    seeds = _production_seeds(requests[block], block, view.rows, queries)
                    stats["unseeded_remaining"] = len(view.rows) - len(seeds) - len(queries)
                else:
                    older, queries, stats = _publication_split(
                        arrow, view.rows, args.recent_years, max_year=args.max_year
                    )
                    assert model is not None
                    clusters, _ = model.predict_from_arrow(
                        {block: older}, arrow, batching_threshold=threshold, total_ram_bytes=args.total_ram_bytes
                    )
                    seeds = {sid: str(cid) for cid, members in clusters.items() for sid in members}
                    if seeds.keys() != set(older) or sum(map(len, clusters.values())) != len(older):
                        raise ValueError(f"Simulated seed coverage differs for {block!r}")
                if not requests and args.shipped_python:
                    raise ValueError("Simulated --recent-years replay is not supported with --shipped-python")
                with tempfile.TemporaryDirectory(dir=root) as temporary:
                    staging = Path(temporary)
                    record = _replay_block(
                        args,
                        model,
                        arrow,
                        hidden,
                        staging,
                        block=block,
                        seeds=seeds,
                        queries=queries,
                        full=full,
                        scored_gold=view.scored(),
                    )
                    record.update(binding=local, counts=stats)
                    write_fresh_json(staging / "receipt.json", record, private=True)
                    rename_with_retry(staging, target)
        records[block] = {**record, "path": (Path(name) / record["path"]).as_posix()}
    pooled_counts: dict[str, dict[str, int]] = {
        view: {
            "queries": 0,
            "linked": 0,
            "new_profile": 0,
            "gold_queries": 0,
            "gold_linkable": 0,
            "gold_correct_links": 0,
            "gold_false_links": 0,
            "gold_missed_links": 0,
        }
        for view in ("overall", "full", "initial_only")
    }
    for record in records.values():
        block_counts = record.get("incremental_counts")
        if block_counts:
            for view, entry in pooled_counts.items():
                for key in entry:
                    entry[key] += int(block_counts[view][key])
    report = {**binding, "incremental_summary": _finalize_incremental_summary(pooled_counts), "blocks": records}
    write_fresh_json(root / "replay.json", report, private=True)
    return report


def main(argv: list[str] | None = None) -> None:
    """Run a production incremental replay without producing any training tasks."""
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("identity-evidence", "block-role-assignments", "model-path", "output-dir"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--role", choices=["gate_thresh", "eps_cal", "dev_test", "final_test"], required=True)
    parser.add_argument("--development", type=Path, help="Clear development decision required for both final replays.")
    parser.add_argument(
        "--timing-runs",
        type=int,
        default=0,
        help="Extra uninstrumented full and incremental calls per dev_test block for the upgrade budget.",
    )
    parser.add_argument("--calibration", type=Path, help="Complete EPS calibration for gate_thresh only.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--recent-years", type=int)
    parser.add_argument("--max-year", type=int, help="Snapshot year, required with --recent-years.")
    mode.add_argument("--incremental-requests", type=Path, help="Directory of exactly this role's incremental bundles.")
    parser.add_argument("--arrivals", type=Path)
    parser.add_argument("--requests-per-block", type=int)
    parser.add_argument("--since", type=datetime.fromisoformat)
    parser.add_argument("--until", type=datetime.fromisoformat)
    parser.add_argument("--batching-threshold", type=int, default=15_000)
    parser.add_argument("--total-ram-bytes", type=int)
    parser.add_argument(
        "--shipped-python", type=Path, help="Interpreter with the published 1.0.0b15 wheel. Use only for 1.5."
    )
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args(argv)
    ledger = load_identity_ledger(args.identity_evidence, load_block_roles(args.block_role_assignments))
    report = replay(args, ledger)
    print(
        json.dumps(
            {
                "blocks": len(report["blocks"]),
                "queries": sum(len(b["queries"]) for b in report["blocks"].values()),
                "incremental_summary": report["incremental_summary"],
            }
        )
    )


if __name__ == "__main__":
    main()
