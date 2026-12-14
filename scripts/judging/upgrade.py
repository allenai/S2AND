"""Freeze the two development comparisons for a recipe upgrade from complete production grids."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from itertools import groupby
from pathlib import Path
from typing import Any

from s2and._sha256 import sha256_file
from s2and.incremental_linking.contracts import canonical_json_digest
from scripts.common.arrow_roots import read_json_object
from scripts.common.block_roles import BANDS, size_band
from scripts.common.bundle_hashes import SHIPPED_MANIFEST_SHA256
from scripts.common.identity_ledger import IdentityLedger
from scripts.eps.changes import Assignments, draw_changes
from scripts.eps.clustering_metrics import MIXED_WEIGHT
from scripts.eps.compare_assignments import _read_block_file
from scripts.eps.evaluate_clustering import _panel, _selection
from scripts.eps.sweep_eps_on_linking_gold import assignment_file

Row = dict[str, Any]


def _same_partition(left: Assignments, right: Assignments) -> bool:
    """Check a bijection of cluster IDs on every complete block, including unlabeled members."""
    for block, assignments in left.items():
        forward, reverse = {}, {}
        for sid, a in assignments.items():
            b = right[block][sid]
            if forward.setdefault(a, b) != b or reverse.setdefault(b, a) != a:
                return False
    return True


def _sample(
    candidate: Assignments,
    reference: Assignments,
    gold: Assignments,
    eligible: dict[str, set[str]],
    *,
    seed: int,
    per_cell: int,
    questions: dict[tuple[str, str, str], Row],
) -> Row:
    """Retain each sample's own probability and eligible fragment-pair volume for sensitivity checks."""
    frame = draw_changes(candidate, reference, gold, eligible, seed=seed, per_cell=per_cell, include_flagged=True)
    sample = []
    for block, rows in groupby(frame["decisions"], key=lambda row: row["block"]):

        def fragment(sid: str, key: str = block) -> tuple[str, str]:
            return candidate[key][sid], reference[key][sid]

        sizes = Counter(map(fragment, eligible[block]))
        known = Counter(map(fragment, gold[block]))
        for row in rows:
            a, b = sorted((row["query_signature_id"], row["targets"]["pair"][0]))
            x, y = fragment(a), fragment(b)
            probability = row.pop("inclusion_probability")
            # The candidate fixes the direction for a pair shared by both comparisons.
            question = questions.setdefault((block, a, b), {**row, "index": len(questions)})
            sample.append(
                {
                    "decision": question["index"],
                    "inclusion_probability": probability,
                    "event_pairs": sizes[x] * sizes[y] - known[x] * known[y],
                }
            )
    return {"seed": seed, "cells": frame["cells"], "population": frame["population"], "sample": sample}


def _match(counts: dict[float, int], target: int, deployment: float) -> float:
    """Choose a physical, bracketed count match without observing development losses."""
    if not min(counts.values()) <= target <= max(counts.values()):
        raise ValueError("The deployable reference grid does not bracket the candidate count")
    return min(counts, key=lambda e: (abs(counts[e] - target), abs(Decimal(str(e)) - Decimal(str(deployment))), e))


def _partitions(
    ledger: IdentityLedger, candidate: list[Path], incumbent: list[Path], design: Row
) -> tuple[dict[str, Assignments], Row]:
    """Load only dev_test grids, independently calibrated at the registered blind fit seed."""
    selections = [_selection(path, ledger) for path, _ in (candidate, incumbent)]
    new, old = selections
    if old["linkage"].get("large_merge_eps") != 0.32 or old["linkage"].get("large_merge_min_size") != 20:
        raise ValueError("Use the full 1.5 reference including its large-merge rule")
    threshold = old["batching_threshold"]
    counts: list[dict[float, int]] = []
    grids = set()
    for arm, (_, root) in zip(selections, (candidate, incumbent), strict=True):
        if (
            arm["screen"]
            or arm["model_seed"] != design["model_seed"]
            or arm["batching_threshold"] != threshold
            or arm["model_manifest_sha256"] == SHIPPED_MANIFEST_SHA256
            or arm["metric"] != "log1p_author_unhappiness"
            or arm["mixed_weight"] != MIXED_WEIGHT
        ):
            raise ValueError("Use two complete calibrations at the registered fit seed and batching threshold")
        grid, route = _panel(ledger, "dev_test", root, arm["model_manifest_sha256"])
        grids.add(tuple(grid))
        minimum = max(0.32, arm["linkage"].get("large_merge_eps", 0))
        deployed = arm["selected_eps"]
        if route != threshold or deployed not in grid or deployed <= minimum:
            raise ValueError("Include each deployment cut on its frozen production grid")
        counts.append(
            {e: sum(int(row["total_clusters"]) for row in panel.values()) for e, panel in grid.items() if e > minimum}
        )
    if len(grids) != 1:
        raise ValueError("Use the same development grid for both arms")
    reverse = _match(counts[1], counts[0][new["selected_eps"]], old["selected_eps"])
    arms = {}
    assignments: dict[str, Assignments] = {}
    for key, (selection, root), arm, eps in (
        ("candidate", candidate, new, new["selected_eps"]),
        ("deployment", incumbent, old, old["selected_eps"]),
        ("reverse", incumbent, old, reverse),
    ):
        if key == "reverse" and eps == old["selected_eps"]:
            assignments[key], arms[key] = assignments["deployment"], arms["deployment"]
            continue
        partition = {}
        digests = {}
        for block in ledger.role_blocks("dev_test"):
            folder = root / ledger.evidence.blocks[block]["dataset"]
            relative = assignment_file(eps)
            digests[block] = sha256_file(folder / relative)
            if read_json_object(folder / "summary.json")["outputs"].get(str(relative)) != digests[block]:
                raise ValueError(f"Unverified assignment for {block} at {eps}")
            partition[block] = _read_block_file(folder / relative)
        assignments[key] = partition
        arms[key] = {
            "model_manifest_sha256": arm["model_manifest_sha256"],
            "calibration_sha256": sha256_file(selection),
            "assignments_sha256": canonical_json_digest(digests),
            "eps": eps,
        }

    return assignments, {
        "arms": arms,
        "batching_threshold": threshold,
        "pooled_counts": {"candidate": counts[0], "reference": counts[1]},
    }


def draw_upgrade(ledger: IdentityLedger, candidate: list[Path], incumbent: list[Path], design: Row) -> Row:
    """Freeze one audit per distinct reference on the same eligible development population."""
    assignments, provenance = _partitions(ledger, candidate, incumbent, design)
    gold, eligible = {}, {}
    dirs = ledger.evidence.dataset_dirs(assignments["candidate"].keys())
    for block, directory in dirs.items():
        view = ledger.for_block(block, dataset_dir=directory)
        for partition in assignments.values():
            view.require_signatures(partition[block])
        gold[block] = view.scored()
        eligible[block] = {sid for sid in view.rows if view.eligibility(sid).fit_ok}
    return provenance | _comparisons(assignments, gold, eligible, design)


def _comparisons(
    assignments: dict[str, Assignments], gold: Assignments, eligible: dict[str, set[str]], design: Row
) -> Row:
    proposed = assignments["candidate"]
    shared = _same_partition(assignments["deployment"], assignments["reverse"])
    questions: dict[tuple[str, str, str], Row] = {}
    comparisons = {}
    status = "draw"
    missing = sorted(set(BANDS) - {size_band(len(block)) for block in proposed.values()})
    if missing:
        status = "hold"
    for i, name in enumerate(("deployment",) if shared else ("deployment", "reverse")):
        reference = assignments[name]
        if _same_partition(proposed, reference):
            status = "stop"
            break
        comparisons[name] = _sample(
            proposed,
            reference,
            gold,
            eligible,
            seed=design["seed"] + i,
            per_cell=design["per_cell"],
            questions=questions,
        )
        if not comparisons[name]["sample"]:
            status = "hold"
    return {
        "role": "dev_test",
        "status": status,
        "shared_reference": shared,
        "unmeasured_bands": missing,
        "comparisons": comparisons,
        "decisions": list(questions.values()),
    }
