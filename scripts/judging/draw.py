"""Freeze linker cutoff questions or paired disagreements before looking at any judgments."""

from __future__ import annotations

import argparse
import bisect
import heapq
import json
import logging
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from random import Random
from typing import Any

import pyarrow.parquet as pq

from s2and._atomic_io import write_fresh_json
from s2and._sha256 import sha256_file
from s2and.incremental_linking.contracts import canonical_json_digest
from scripts.common.arrow_roots import read_json_object
from scripts.common.block_roles import load_block_roles
from scripts.common.identity_ledger import BlockEligibility, IdentityLedger, load_identity_ledger
from scripts.common.release_evidence import paired_replays, read_replay
from scripts.common.stage0_invariants import PROVISIONAL_CUTOFFS_MARKER
from scripts.judging.decision_capture import targets_match
from scripts.judging.scoring import VIEWS, warn_linker_support

DIRECTIONS = ("candidate", "incumbent", "switch")
Row = dict[str, Any]


def _capture(path: Path, manifest: Row, block: str, view: str) -> dict[str, Row]:
    record = manifest["blocks"][block]
    source = path.parent / record["path"]
    attachments = manifest["role"] != "gate_thresh" and view == "initial_only"
    if attachments:
        source = source.parent / "attachments" / source.name
    digest = record["attachments_sha256" if attachments else "sha256"]
    if sha256_file(source) != digest:
        raise ValueError(f"Decision capture changed for {block!r}")
    # The recorder writes one row per query and replay checks coverage before binding the file.
    columns = ["query_signature_id", "query_view", "final_action"]
    if manifest["role"] == "gate_thresh":
        columns += ["chosen_probability", "candidate_signature_ids", "exclusion_reason"]
    else:
        columns += ["target_signature_ids", "target_seed_signature_ids"]
    return {
        row["query_signature_id"]: row
        for batch in pq.ParquetFile(source).iter_batches(columns=columns, use_threads=False, batch_size=1024)
        for row in batch.to_pylist()
        if row["query_view"] == view
    }


def _priority(seed: int, block: str, query: str) -> str:
    # A changed question keeps its sampling priority, even if it crosses a score boundary.
    return canonical_json_digest([seed, block, query])


def _decision(block: str, query: str, view: str, targets: dict[str, list[str]], design: Row) -> Row:
    shown = {}
    for arm, members in targets.items():
        ordered = sorted(members)
        if not ordered or query in members or len(ordered) != len(set(ordered)):
            raise ValueError(f"Invalid decision-time target for {block!r}, {query!r}")
        targets[arm] = ordered
        # Sample identically across arms when the same evidence is available.
        rng = Random(canonical_json_digest([design["seed"], block, query, ordered]))
        shown[arm] = rng.sample(ordered, min(len(ordered), design["max_shown"]))
    return {"block": block, "query_signature_id": query, "view": view, "targets": targets, "shown": shown}


def _same_replay(first: Row, second: Row) -> None:
    if any(first[key] != second[key] for key in ("model_manifest_sha256", "eps", "batching_threshold")):
        raise ValueError("Use one production model, EPS and batching threshold per arm")


def _eligible(view: BlockEligibility, query: str, members: list[str]) -> bool:
    return all(view.eligibility(sid).fit_ok for sid in (query, *members))


def _gate_rows(args: argparse.Namespace, ledger: IdentityLedger, design: Row, report: Row) -> Iterator[Row]:
    natural, simulated = (
        read_replay(path, ledger, "gate_thresh", kind)
        for path, kind in ((args.natural, "natural"), (args.simulated, "simulated"))
    )
    _same_replay(natural, simulated)
    if simulated.get("max_year") is None:
        raise ValueError("Rebuild the simulated replay with the frozen snapshot year")
    calibration = read_json_object(args.calibration)
    digest = sha256_file(args.calibration)
    if (
        natural["calibration_sha256"] != digest
        or simulated["calibration_sha256"] != digest
        or natural["model_manifest_sha256"] != sha256_file(args.model_path / "manifest.json")
        or calibration["model_manifest_sha256"] != natural["model_manifest_sha256"]
        or calibration["selected_eps"] != natural["eps"]
        or calibration["screen"]
        or calibration["role"] != "eps_cal"
    ):
        raise ValueError("Cutoff questions must follow this complete EPS sweep")
    report.update(
        model_manifest_sha256=natural["model_manifest_sha256"],
        calibration_sha256=digest,
        eps=natural["eps"],
        grid=[r["eps"] for r in calibration["curve"]],
        request_sha256=canonical_json_digest(
            [
                natural["since"],
                natural["until"],
                natural["requests_per_block"],
                natural["arrivals_sha256"],
                natural["batching_threshold"],
                simulated["recent_years"],
                simulated["max_year"],
                {
                    b: [
                        record["binding"]["request_sha256"],
                        record["queries"],
                        record["seed_sha256"],
                        simulated["blocks"][b]["queries"],
                    ]
                    for b, record in natural["blocks"].items()
                },
            ]
        ),
    )
    # Keep action coverage outside the frozen questions. A cutoff change alone
    # can flip a link to an abstention without changing the evidence to judge.
    omitted: dict[str, Counter[str]] = {v: Counter() for v in VIEWS}
    for block in sorted(natural["blocks"]):
        eligibility = ledger.for_block(block)
        for view, path, replay in (("full", args.simulated, simulated), ("initial_only", args.natural, natural)):
            counts: Counter[str] = Counter()
            report["population"][view][block] = counts
            for sid, row in _capture(path, replay, block, view).items():
                counts["queries"] += 1
                if row["exclusion_reason"]:
                    counts[row["exclusion_reason"]] += 1
                    continue
                target = row["candidate_signature_ids"]
                score = row["chosen_probability"]
                if not target or score is None or not 0 <= score <= 1:
                    raise ValueError("Unscored ordinary gate decision")
                if not _eligible(eligibility, sid, target):
                    counts["ineligible"] += 1
                    omitted[view][row["final_action"]] += 1
                    continue
                counts[row["final_action"]] += 1
                cell = bisect.bisect_right(design["score_edges"], score)
                decision = _decision(block, sid, view, {"choice": target}, design)
                yield {**decision, "score": score, "stratum": f"{view}/{cell}"}
    for view, dropped in omitted.items():
        if dropped:
            total = dropped.copy()
            for counts in report["population"][view].values():
                total.update(counts)
            logging.getLogger(__name__).warning(
                "%s cutoff eligibility excluded %d/%d ordinary links and %d/%d ordinary abstentions. "
                "Check coverage before interpreting the cutoff. Sampling weights cover only eligible choices.",
                view,
                dropped["link"],
                total["link"],
                dropped["abstain"],
                total["abstain"],
            )


def _link_rows(args: argparse.Namespace, ledger: IdentityLedger, design: Row, report: Row) -> Iterator[Row]:
    left, right, report["arms"] = paired_replays(ledger, args.role, args.candidate, args.incumbent)
    omitted: dict[str, Counter[str]] = {v: Counter() for v in VIEWS}
    for block in sorted(left["blocks"]):
        eligibility = ledger.for_block(block)
        for view in VIEWS:
            if view == "initial_only" and len(eligibility.rows) <= left["batching_threshold"]:
                continue
            candidate = _capture(args.candidate, left, block, view)
            incumbent = _capture(args.incumbent, right, block, view)
            counts: Counter[str] = Counter()
            report["population"][view][block] = counts
            for position, sid in enumerate(sorted(candidate.keys() | incumbent.keys()), start=1):
                if sid not in candidate or sid not in incumbent:
                    counts["unpaired"] += 1
                    report["unpaired"].append(
                        {
                            "view": view,
                            "block": block,
                            "query_signature_id": sid,
                            "only": "candidate" if sid in candidate else "incumbent",
                        }
                    )
                    continue
                sides = {"candidate": candidate[sid], "incumbent": incumbent[sid]}
                targets = {}
                for arm, row in sides.items():
                    if row["final_action"] == "link":
                        if not row["target_signature_ids"] or not row["target_seed_signature_ids"]:
                            raise ValueError("A linked target must identify its decision-time seeds")
                        targets[arm] = row["target_signature_ids"]
                    elif row["final_action"] != "abstain":
                        raise ValueError("Unknown final linker action")
                direction = "agreement"
                overlap = None
                if len(targets) == 1:
                    direction = next(iter(targets))
                elif len(targets) == 2:
                    # Earlier attachments can give the same complete target two disjoint seed histories.
                    shared_seed = targets_match(
                        sides["candidate"]["target_seed_signature_ids"], sides["incumbent"]["target_seed_signature_ids"]
                    )
                    left_ids, right_ids = set(targets["candidate"]), set(targets["incumbent"])
                    if left_ids == right_ids:
                        if not shared_seed:
                            overlap = "identical_target_disjoint_seeds"
                    else:
                        if not shared_seed:
                            direction = "switch"
                        if not left_ids.isdisjoint(right_ids):
                            overlap = f"partial_overlap_{direction}"
                if not _eligible(eligibility, sid, [s for ids in targets.values() for s in ids]):
                    counts["ineligible"] += 1
                    omitted[view][direction] += 1
                    continue
                counts["decisions"] += 1
                counts[direction] += 1
                if overlap:
                    counts[overlap] += 1
                if direction == "agreement":
                    continue
                decision = _decision(block, sid, view, targets, design)
                if direction == "switch" and set(decision["shown"]["candidate"]) == set(decision["shown"]["incumbent"]):
                    raise ValueError(
                        f"Indistinguishable {view} switch in {block!r} at sorted query {position}. "
                        "Distinct targets yielded the same display. Resolve before judging"
                    )
                yield {**decision, "direction": direction, "stratum": f"{view}/{direction}"}
    for view, dropped in omitted.items():
        changes = sum(dropped[k] for k in DIRECTIONS)
        if changes:
            retained = sum(counts[k] for counts in report["population"][view].values() for k in DIRECTIONS)
            warning = (
                f"{view} linker eligibility excluded {changes}/{changes + retained} paired changes "
                f"({dropped['candidate']} candidate only, {dropped['incumbent']} incumbent only, "
                f"{dropped['switch']} switches) and {dropped['agreement']} agreements. "
                "Results cover eligible decisions only."
            )
            report.setdefault("warnings", []).append(warning)
            logging.getLogger(__name__).warning(warning)


def _allocate(sizes: dict[str, int], budget: int, floor: int) -> dict[str, int]:
    """Allocate a fixed decision budget proportionally with a floor and no replacement."""
    take = {k: min(floor, n) for k, n in sizes.items()}
    if sum(take.values()) > budget:
        raise ValueError("Decision budget is too small for the minimum per direction")
    for _ in range(min(budget, sum(sizes.values())) - sum(take.values())):
        key = max((k for k in sorted(sizes) if take[k] < sizes[k]), key=lambda k: sizes[k] / (1 + take[k]))
        take[key] += 1
    return take


def _sample(rows: Iterator[Row], report: Row, design: Row) -> None:
    gate = report["study"] == "cutoff"
    limit = design["per_band" if gate else "per_view"]
    pools: dict[str, list[tuple[int, Row]]] = defaultdict(list)
    counts: Counter[str] = Counter()
    fingerprints: dict[str, dict[str, str]] = {view: {} for view in VIEWS}
    for row in rows:
        cell = row["stratum"]
        priority = _priority(design["seed"], row["block"], row["query_signature_id"])
        if gate:
            fingerprints[row["view"]][priority] = canonical_json_digest(row)
        counts[cell] += 1
        heapq.heappush(pools[cell], (-int(priority, 16), row))
        if len(pools[cell]) > limit:
            heapq.heappop(pools[cell])
    if gate:
        report["frame_sha256"] = {view: canonical_json_digest(fingerprints[view]) for view in VIEWS}
    for view in VIEWS:
        keys = range(len(design["score_edges"]) + 1) if gate else DIRECTIONS
        sizes = {f"{view}/{key}": counts[f"{view}/{key}"] for key in keys}
        quotas = {k: min(limit, n) for k, n in sizes.items()} if gate else _allocate(sizes, limit, design["floor"])
        for cell, n in sizes.items():
            take = quotas[cell]
            p = take / n if n else None
            report["cells"][cell] = {"eligible": n, "drawn": take, "inclusion_probability": p}
            for _, row in sorted(pools[cell], reverse=True)[:take]:
                report["decisions"].append({**row, "inclusion_probability": p})


def _check_frame(report: Row, previous: Row) -> None:
    if (
        previous.get("status") != "ready"
        or previous.get("study") != "cutoff"
        or any(report[k] != previous[k] for k in ("request_sha256", "design_sha256", "grid"))
        or any(report.get(k) != value for k, value in previous["ledger"].items())
    ):
        raise ValueError("Compare only a successful cutoff study on the same requests, grid and design")
    changed = [v for v in VIEWS if previous["frame_sha256"][v] != report["frame_sha256"][v]]
    report["changed_views"] = changed
    report["round"] = previous["round"] + bool(changed)
    report["status"] = "stable" if not changed else "draw" if report["round"] == 2 else "hold"


def draw(args: argparse.Namespace, ledger: IdentityLedger) -> Row:
    """Compute inclusion probabilities and bind the entire eligible cutoff frame before any reuse."""
    design = read_json_object(args.design)
    gate = args.study == "cutoff"
    fields = {
        "cutoff": ("max_shown", "per_band", "min_labels", "min_blocks", "min_band"),
        "linker": ("max_shown", "per_view", "floor"),
        "upgrade": ("per_cell",),
    }[args.study]
    if (
        any(type(design[k]) is not int or design[k] < 1 for k in fields)
        or type(design["seed"]) is not int
        or design["seed"] < 0
    ):
        raise ValueError("Use positive integer quotas and support, and a nonnegative seed")
    report: Row = {
        "study": args.study,
        **ledger.bindings,
        "design": design,
        "design_sha256": sha256_file(args.design),
        "seed": design["seed"],
    }
    if args.study == "upgrade":
        from scripts.judging.upgrade import draw_upgrade

        if type(design.get("model_seed")) is not int or design["model_seed"] < 0:
            raise ValueError("Register the blind fit seed in model_seed")
        return report | draw_upgrade(ledger, args.candidate, args.incumbent, design)
    if gate:
        edges = design["score_edges"]
        if (
            not edges
            or sorted(set(edges)) != edges
            or not all(0 < x < 1 for x in edges)
            or design["min_blocks"] < 2
            or design["min_band"] > design["per_band"]
        ):
            raise ValueError("Expected ordered interior score edges and attainable multi-block support")
    report.update(
        {
            "role": "gate_thresh" if gate else args.role,
            "cells": {},
            "population": {v: {} for v in VIEWS},
            "decisions": [],
            "unpaired": [],
            "status": "draw",
            "round": 1,
        }
    )
    rows = (_gate_rows if gate else _link_rows)(args, ledger, design, report)
    _sample(rows, report, design)
    if gate:
        marker = read_json_object(args.model_path / PROVISIONAL_CUTOFFS_MARKER)
        prior = marker.get("cutoff_study_sha256")
        if prior is not None:
            if not args.previous or sha256_file(args.previous) != prior:
                raise ValueError("The gated model requires the original judged cutoff result for comparison")
            report["previous_sha256"] = prior
            _check_frame(report, read_json_object(args.previous))
        elif args.previous:
            raise ValueError("This preliminary model has no applied cutoff study")
    elif report["unpaired"]:
        report["status"] = "hold"
    else:
        warn_linker_support(report)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="study", required=True)
    gate = sub.add_parser("cutoff")
    link = sub.add_parser("linker")
    upgrade = sub.add_parser("upgrade", help="Compare deployment and pooled reverse match on dev_test only.")
    for cmd in (gate, link, upgrade):
        for name in ("identity-evidence", "block-role-assignments", "design", "output-json"):
            cmd.add_argument("--" + name, type=Path, required=True)
    for name in ("natural", "simulated", "calibration", "model-path"):
        gate.add_argument("--" + name, type=Path, required=True)
    gate.add_argument("--previous", type=Path)
    link.add_argument("--role", choices=("dev_test", "final_test"), required=True)
    for arm in ("candidate", "incumbent"):
        link.add_argument(f"--{arm}", type=Path, required=True)
        upgrade.add_argument(f"--{arm}", type=Path, nargs=2, metavar=("CALIBRATION", "DEV_GRID"), required=True)
    args = parser.parse_args(argv)
    if args.output_json.exists():
        raise FileExistsError(args.output_json)
    ledger = load_identity_ledger(args.identity_evidence, load_block_roles(args.block_role_assignments))
    report = draw(args, ledger)
    write_fresh_json(args.output_json, report, private=True)
    cells = report.get("cells") or {k: v["cells"] for k, v in report["comparisons"].items()}
    print(json.dumps({"status": report["status"], "decisions": len(report["decisions"]), "cells": cells}))
    if report["status"] == "stop":
        raise SystemExit("No upgrade win possible against an identical partition")
    if report["status"] == "hold":
        raise SystemExit("Hold for unresolved coverage or repeated calibration changes")


if __name__ == "__main__":
    main()
