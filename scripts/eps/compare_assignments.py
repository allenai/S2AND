"""Score a candidate's full-block assignments against an incumbent's on the same blocks and gold.

The scorecard has four rows, pooled and per freeze size band: full-block cluster count change,
mention-weighted ORCID B3, author unhappiness (with author-weighted B3 F1 alongside), and a census
of large joins and splits. A count change is not a bar. Past 2% it adds a blind event review.
Deltas are candidate minus incumbent in percentage points (+0.30 pts = +0.003 raw).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from statistics import median
from typing import Any

import pandas as pd
import pyarrow as pa

from s2and._atomic_io import write_fresh_json
from s2and._sha256 import sha256_file
from s2and.metrics import author_b3_sums
from scripts.common.arrow_roots import read_json_object, resolved_manifest_artifact_path
from scripts.common.block_roles import BANDS, load_block_roles
from scripts.common.identity_ledger import IdentityLedger, load_identity_ledger
from scripts.common.release_evidence import paired_replays
from scripts.eps.changes import (
    GOLD_JOIN_LIMIT,
    GOLD_SPLIT_LIMIT,
    MANDATORY_TOP_PROFILES,
    MIN_FRAGMENT,
    PAIR_LIMIT,
    Assignments,
    census,
    draw_changes,
    mandatory_profiles,
)
from scripts.eps.clustering_metrics import (
    UPGRADE_SLICES,
    Panel,
    block_score,
    compare_fits,
    first_names,
    pool_scores,
    scope_blocks,
)
from scripts.intake.gate_public_snapshot import load_paper_id_set

SIDES = ("candidate", "incumbent")
VIEWS = ("repeated", "with_singletons")
ALLOWED_ROLES = ("dev_test", "final_test")
METADATA_JSON_FILES = frozenset({"plan.json", "summary.json", "manifest.json"})
B3_KEYS = ("b3_precision", "b3_recall", "b3_f1")
# Pre-registered release bars, in points.
BARS = {
    "pooled_b3_f1_pts": -0.30,
    "pooled_b3_precision_pts": -0.10,
    "band_b3_f1_pts": -1.0,
    "pooled_unhappiness_pts": 0.30,
    "band_unhappiness_pts": 1.0,
}
# A cluster count has no cost of its own. Past this change, judges review the events behind it.
COUNT_REVIEW_PCT = 2
# Symmetric severe career-break diagnostic (informational; exact integer percentage-point check).
SEVERE_BREAK_MIN_MENTIONS = 20
SEVERE_BREAK_MIN_DROP_PCT = 30
# Advisory owner-review thresholds for incremental link-rate / Gold-recall drops (in percentage points).
INCREMENTAL_LINK_RATE_DROP_PTS = 5.0
INCREMENTAL_GOLD_RECALL_DROP_PTS = 2.0


def read_assignments(path: Path | Mapping[str, Path]) -> Assignments:
    """Read a diagnostic directory or manifest, or the verified files for a frozen role."""
    files = _assignment_files(path) if isinstance(path, Path) else path
    return {block: _read_block_file(file) for block, file in files.items()}


def _assignment_files(path: Path, manifest: dict[str, Any] | None = None) -> dict[str, Path]:
    """Resolve a block manifest before reading any block's signature assignments."""
    if path.is_dir():
        found = [
            item
            for item in sorted(path.iterdir())
            if item.suffix in {".json", ".parquet"} and item.name not in METADATA_JSON_FILES
        ]
        files = {item.stem: item for item in found}
        if len(files) != len(found):
            raise ValueError(f"Two assignment files share a block name in {path}")
    else:
        if manifest is None:
            manifest = read_json_object(path)
        if not isinstance(manifest.get("blocks"), dict):
            raise ValueError(f"Expected a directory or a {{'blocks': {{block: file}}}} manifest: {path}")
        if manifest.get("kind") == "natural":
            return {
                block: (path.parent / record["path"]).with_name("assignments.parquet")
                for block, record in manifest["blocks"].items()
            }
        files = {str(block): path.parent / str(file) for block, file in manifest["blocks"].items()}
    return files


def _read_block_file(path: Path) -> dict[str, str]:
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path, columns=["signature_id", "cluster_id"])
        if frame.isna().to_numpy().any():
            raise ValueError(f"Missing signature or cluster IDs in {path}")
        pairs = list(zip(frame["signature_id"].astype(str), frame["cluster_id"].astype(str), strict=True))
        if len({signature for signature, _ in pairs}) != len(pairs):
            raise ValueError(f"Duplicate signature IDs in {path}")
        return dict(pairs)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or any(not isinstance(value, str | int) for value in payload.values()):
        raise ValueError(f"Expected a JSON object mapping signature IDs to cluster IDs: {path}")
    return {str(signature): str(cluster) for signature, cluster in payload.items()}


def require_same_signatures(
    candidate: Assignments,
    incumbent: Assignments,
    requests: Mapping[str, set[str]] | None = None,
    *,
    expected_blocks: set[str] | None = None,
) -> None:
    """Require both sides, and the full requests/block set when given, to match exactly."""
    if not candidate:
        raise ValueError("Candidate assignments are empty; expected at least one block")
    if candidate.keys() != incumbent.keys():
        raise ValueError(f"Block sets differ: {sorted(candidate.keys() ^ incumbent.keys())[:5]}")
    if expected_blocks is not None and candidate.keys() != expected_blocks:
        missing = sorted(expected_blocks - candidate.keys())[:5]
        extra = sorted(candidate.keys() - expected_blocks)[:5]
        raise ValueError(f"Assigned blocks do not match expected role blocks: missing={missing} extra={extra}")
    if requests is not None and candidate.keys() != requests.keys():
        diff_blocks = sorted(candidate.keys() ^ requests.keys())[:5]
        raise ValueError(f"Assigned blocks differ from request blocks: {diff_blocks}")
    for block, assignments in candidate.items():
        expected = {"incumbent": incumbent[block].keys()}
        if requests is not None:
            expected["request"] = requests[block]
        for side, signatures in expected.items():
            if differing := assignments.keys() ^ signatures:
                raise ValueError(
                    f"Candidate and {side} signature IDs differ for {block!r}: "
                    f"{len(differing)} differ, e.g. {sorted(differing)[:3]}"
                )


def _section(
    blocks: list[str], panels: dict[tuple[str, str], Panel], joins: Counter[str], splits: Counter[str]
) -> dict[str, Any]:
    totals = {}
    rates = {}
    for key, panel in panels.items():
        totals[key], rates[key] = pool_scores(panel[b] for b in blocks)

    def delta(view: str, key: str) -> float | None:
        candidate, incumbent = rates[("candidate", view)], rates[("incumbent", view)]
        return None if candidate is None or incumbent is None else 100 * (candidate[key] - incumbent[key])

    new, old = totals["candidate", "with_singletons"], totals["incumbent", "with_singletons"]
    clusters = old["total_clusters"]
    section: dict[str, Any] = {
        "blocks": len(blocks),
        "signatures": int(new["signatures"]),
        "candidate_clusters": int(new["total_clusters"]),
        "incumbent_clusters": int(clusters),
        "cluster_drift_pct": 100 * (new["total_clusters"] / clusters - 1) if clusters else None,
        "candidate_gold_clusters": int(new["clusters"]),
        "incumbent_gold_clusters": int(old["clusters"]),
        "new_join_pairs": sum(joins[b] for b in blocks),
        "new_split_pairs": sum(splits[b] for b in blocks),
    }
    for view in VIEWS:
        b3 = {}
        for side in SIDES:
            metrics = rates[side, view]
            b3[side] = {key: metrics[key] for key in B3_KEYS} if metrics else None
        section[f"b3_{view}"] = b3 | {"delta_pts": {key: delta(view, key) for key in B3_KEYS}}
    # Mention B3 and the Gold cluster count have their own fields on the card.
    author = {}
    for side in SIDES:
        metrics = rates[side, "with_singletons"]
        author[side] = {k: v for k, v in metrics.items() if k not in (*B3_KEYS, "clusters")} if metrics else None
    section["author"] = author | {
        "delta_unhappiness_pts": delta("with_singletons", "author_unhappiness"),
        "delta_log1p_unhappiness_pts": delta("with_singletons", "log1p_author_unhappiness"),
        "delta_author_f1_pts": delta("with_singletons", "author_f1"),
    }
    return section


def _severe_career_breaks(
    candidate: Assignments, incumbent: Assignments, gold: Mapping[str, Mapping[str, str]]
) -> dict[str, Any]:
    """Count sizeable Gold authors whose main-cluster share drops or recovers by at least 30 points."""
    sizeable = 0
    created = 0
    repaired = 0
    created_ge50 = 0
    repaired_ge50 = 0
    worst: list[dict[str, Any]] = []
    for block in sorted(candidate):
        labels = {sid: orcid for sid, orcid in gold.get(block, {}).items() if sid in candidate[block]}
        by_orcid: dict[str, list[str]] = {}
        for sid, orcid in labels.items():
            by_orcid.setdefault(orcid, []).append(sid)
        cand_map, inc_map = candidate[block], incumbent[block]
        for orcid in sorted(by_orcid):
            sids = by_orcid[orcid]
            n = len(sids)
            if n < SEVERE_BREAK_MIN_MENTIONS:
                continue
            sizeable += 1
            cand_max = max(Counter(cand_map[s] for s in sids).values())
            inc_max = max(Counter(inc_map[s] for s in sids).values())
            if (inc_max - cand_max) * 100 >= SEVERE_BREAK_MIN_DROP_PCT * n:
                created += 1
                if n >= 50:
                    created_ge50 += 1
                worst.append(
                    {
                        "block": block,
                        "mentions": n,
                        "incumbent_share": inc_max / n,
                        "candidate_share": cand_max / n,
                        "share_drop_pts": 100 * (inc_max - cand_max) / n,
                    }
                )
            elif (cand_max - inc_max) * 100 >= SEVERE_BREAK_MIN_DROP_PCT * n:
                repaired += 1
                if n >= 50:
                    repaired_ge50 += 1
    worst.sort(key=lambda row: (-row["mentions"], -row["share_drop_pts"], row["block"]))
    return {
        "min_mentions": SEVERE_BREAK_MIN_MENTIONS,
        "min_share_drop_pts": SEVERE_BREAK_MIN_DROP_PCT,
        "sizeable_authors": sizeable,
        "created": created,
        "repaired": repaired,
        "created_ge50": created_ge50,
        "repaired_ge50": repaired_ge50,
        "top_created": worst[:10],
    }


def _incremental_comparison(candidate: Mapping[str, Any], incumbent: Mapping[str, Any]) -> dict[str, Any]:
    """Compare aggregate incremental link-rate, new-profile and Gold-recall metrics across views."""
    views: dict[str, Any] = {}
    for view in ("overall", "full", "initial_only"):
        cand = candidate.get(view)
        inc = incumbent.get(view)
        if not cand or not inc:
            continue
        c_rate, i_rate = cand.get("link_rate"), inc.get("link_rate")
        c_rec, i_rec = cand.get("gold_recall"), inc.get("gold_recall")
        c_new, i_new = int(cand.get("new_profile", 0)), int(inc.get("new_profile", 0))
        views[view] = {
            "queries": int(cand.get("queries", 0)),
            "candidate_link_rate": c_rate,
            "incumbent_link_rate": i_rate,
            "delta_link_rate_pts": None if c_rate is None or i_rate is None else 100 * (c_rate - i_rate),
            "candidate_new_profiles": c_new,
            "incumbent_new_profiles": i_new,
            "new_profile_change_pct": 100 * (c_new - i_new) / i_new if i_new else None,
            "gold_linkable": int(cand.get("gold_linkable", 0)),
            "candidate_gold_recall": c_rec,
            "incumbent_gold_recall": i_rec,
            "delta_gold_recall_pts": None if c_rec is None or i_rec is None else 100 * (c_rec - i_rec),
            "candidate_gold_false_links": int(cand.get("gold_false_links", 0)),
            "incumbent_gold_false_links": int(inc.get("gold_false_links", 0)),
        }
    warnings: list[str] = []
    full = views.get("full")
    if full:
        delta_lr = full["delta_link_rate_pts"]
        if delta_lr is not None and delta_lr < -INCREMENTAL_LINK_RATE_DROP_PTS:
            new_pct = full["new_profile_change_pct"]
            new_note = f"; new profiles {new_pct:+.1f}%" if new_pct is not None else ""
            warnings.append(
                f"Incremental full-name link rate changed by {delta_lr:+.2f} pts "
                f"({full['incumbent_link_rate']:.1%} -> {full['candidate_link_rate']:.1%}{new_note}). "
                "Review fragmentation explicitly with the release owner."
            )
        delta_rec = full["delta_gold_recall_pts"]
        if delta_rec is not None and delta_rec < -INCREMENTAL_GOLD_RECALL_DROP_PTS:
            warnings.append(
                f"Incremental full-name Gold recall changed by {delta_rec:+.2f} pts "
                f"({full['incumbent_gold_recall']:.1%} -> {full['candidate_gold_recall']:.1%}). "
                "Review incremental missed links explicitly with the release owner."
            )
    return {"views": views, "warnings": warnings}


def _count_moved(section: Mapping[str, Any]) -> bool:
    """Tell whether the cluster count moved past the review limit."""
    # Integer arithmetic avoids a floating point trigger on exactly ±2%.
    before = section["incumbent_clusters"]
    return abs(section["candidate_clusters"] - before) * 100 > COUNT_REVIEW_PCT * before


def _flags(
    sections: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    flags = []
    for scope, section in sections.items():
        f1 = section["b3_repeated"]["delta_pts"]["b3_f1"]
        unhappiness = section["author"]["delta_unhappiness_pts"]
        f1_bar, unhappiness_bar = (
            (BARS["pooled_b3_f1_pts"], BARS["pooled_unhappiness_pts"])
            if scope == "pooled"
            else (BARS["band_b3_f1_pts"], BARS["band_unhappiness_pts"])
        )
        if scope != "pooled" and section["blocks"] and (f1 is None or unhappiness is None):
            flags.append(f"{scope}: insufficient eligible labels for the band checks")
        if f1 is not None and f1 < f1_bar:
            flags.append(f"{scope}: B3 F1 fell {f1:+.2f} pts, below the {f1_bar:+.2f} bar")
        if unhappiness is not None and unhappiness > unhappiness_bar:
            flags.append(
                f"{scope}: author unhappiness rose {unhappiness:+.2f} pts, above the {unhappiness_bar:+.2f} bar"
            )
    if sections["pooled"]["b3_repeated"]["delta_pts"]["b3_f1"] is None:
        flags.append("pooled: repeated-ORCID B3 metrics unavailable (no eligible repeated gold scored)")
    if sections["pooled"]["author"]["delta_unhappiness_pts"] is None:
        flags.append("pooled: author unhappiness unavailable (no eligible gold scored)")
    precision = sections["pooled"]["b3_repeated"]["delta_pts"]["b3_precision"]
    if precision is not None and precision < BARS["pooled_b3_precision_pts"]:
        flags.append(
            f"pooled: B3 precision fell {precision:+.2f} pts, below the {BARS['pooled_b3_precision_pts']:+.2f} bar"
        )
    return flags


def compare(
    candidate: Assignments,
    incumbent: Assignments,
    gold: Mapping[str, Mapping[str, str]],
    *,
    requests: Mapping[str, set[str]] | None = None,
    expected_blocks: set[str] | None = None,
    top: int = 20,
    dataset_dirs: Mapping[str, Path] | None = None,
    strata: Mapping[str, str] | None = None,
    seed: int = 42,
    shareable_titles: Mapping[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Build the four-row scorecard.

    Args:
        candidate: Candidate assignments by block.
        incumbent: Incumbent assignments by block, on the same signatures.
        gold: Score-eligible ``{signature_id: orcid}`` by block; blocks without gold still count.
        requests: Optional full request signature IDs by block, checked against both sides.
        expected_blocks: Optional frozen block set that candidate/incumbent must match exactly.
        top: Number of largest joins and splits to display per direction.
        dataset_dirs: Frozen request directories for paired diagnostics including namesake joins.
        strata: Optional frozen origin and size strata for the paired comparison.
        seed: Paired block bootstrap seed.
        shareable_titles: Eligible signature IDs with a permitted nonempty title per block, if checked.

    Returns:
        The pooled and per-band scorecard, the join census, and the failed bars.
    """
    if top < 1:
        raise ValueError("top must be positive")
    require_same_signatures(candidate, incumbent, requests, expected_blocks=expected_blocks)
    joins = census(candidate, incumbent, gold, top, joins=True, shareable_titles=shareable_titles)
    splits = census(incumbent, candidate, gold, top, joins=False, shareable_titles=shareable_titles)
    panels: dict[tuple[str, str], Panel] = {(side, view): {} for side in SIDES for view in VIEWS}
    for block in sorted(candidate):
        block_gold = gold.get(block, {})
        labels = {signature: orcid for signature, orcid in block_gold.items() if signature in candidate[block]}
        counts = Counter(labels.values())
        # Authors are block-local, so pooled sums never join two blocks' identities.
        repeated = {sid: orcid for sid, orcid in labels.items() if counts[orcid] >= 2}
        names = first_names(dataset_dirs[block], labels) if dataset_dirs is not None else {}
        for side, assignments in (("candidate", candidate[block]), ("incumbent", incumbent[block])):
            panels[side, "with_singletons"][block] = block_score(labels, assignments, names)
            panels[side, "repeated"][block] = author_b3_sums(repeated, assignments)
    new, old = panels["candidate", "with_singletons"], panels["incumbent", "with_singletons"]
    scopes = scope_blocks(new)
    sections = {
        scope: _section(scopes.get(scope, []), panels, joins["counts"], splits["counts"])
        for scope in ("pooled", *BANDS)
    }
    failures = _flags(sections)
    audits = []
    count_moved = False
    for scope, section in sections.items():
        if _count_moved(section):
            count_moved = True
            audits.append(
                f"{scope}: cluster count changed {section['cluster_drift_pct']:+.2f}%. "
                "Judge the candidate's join and split events blind."
            )
    for direction, events in (("joins", joins), ("splits", splits)):
        if cases := events["reviews"]:
            is_join = direction == "joins"
            chosen = mandatory_profiles(cases, joins=is_join)
            gold_limit = GOLD_JOIN_LIMIT if is_join else GOLD_SPLIT_LIMIT
            kind = "different-Gold" if is_join else "same-Gold"
            audits.append(
                f"Review {len(chosen)} of {len(cases)} flagged whole profiles for {direction}, including all "
                f"fragments: the {MANDATORY_TOP_PROFILES} largest and each with at least {gold_limit} {kind} pairs."
            )
            if small := sum(not case["events"] for case in cases):
                verb = "joins" if is_join else "splits"
                audits.append(
                    f"{small} of the flagged {direction} are below the size threshold. "
                    f"Each {verb} at least {gold_limit} pairs of mentions with {kind} ORCIDs."
                )
            if shareable_titles is not None and (limited := sum(0 in case["shareable_titles"] for case in cases)):
                audits.append(f"{limited} flagged {direction} profiles have fragments without a permitted title.")
        if large := len(events["large"]):
            audits.append(f"{large} new {direction} exceed {PAIR_LIMIT} new pairs, smaller piece >= {MIN_FRAGMENT}.")
        if snow := len(events["snowballs"]):
            audits.append(
                f"{snow} snowball clusters exceed {PAIR_LIMIT} total new pairs for {direction}. Audit every fragment."
            )
    report = {
        "units": "candidate minus incumbent in percentage points, except count drift in percent",
        "bars": BARS,
        "large_merge_pairs": PAIR_LIMIT,
        "min_fragment_size": MIN_FRAGMENT,
        "pooled": sections["pooled"],
        "bands": {band: sections[band] for band in BANDS},
        "top_joins": joins["top"],
        "large_joins": joins["large"],
        "snowball_merges": joins["snowballs"],
        "top_splits": splits["top"],
        "large_splits": splits["large"],
        "snowball_splits": splits["snowballs"],
        "join_profiles": joins["reviews"],
        "split_profiles": splits["reviews"],
        "severe_career_breaks": _severe_career_breaks(candidate, incumbent, gold),
        "card_failures": failures,
        # The net count hides the two flows behind it, so a change in either direction reviews both.
        "count_reviews": ["join", "split"] if count_moved else [],
        "required_audits": audits,
        "flags": failures + audits,
    }
    if dataset_dirs is not None:
        report["paired"] = compare_fits({0: new}, {0: old}, draws=10000, seed=seed, strata=strata, frozen=True)
    return report


def _pts(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.2f}"


def render_markdown(report: Mapping[str, Any]) -> str:
    """Lead with the primary change, then show the limits and review examples."""
    lines = [f"**{report['status']}**", ""] if "status" in report else []
    if report.get("role") == "dev_test" and "arms" not in report:
        lines = ["**Development diagnostic only. Paired production replay evidence is missing.**", ""]
    if timing := report.get("inference"):
        lines += [
            f"Median inference time changed by {timing['change_pct']:+.2f}% over "
            f"{timing['runs']} repetitions of the full and incremental workload. The limit is +10%.",
            "",
        ]
    paired = report.get("paired", {}).get("scopes", {})
    lines += [
        "Lower log-weighted author unhappiness is better. Changes are " + report["units"] + ".",
        "",
        "| Scope | Blocks | Δ U_log1p | Paired 95% interval | Count change | "
        "Δ B³ F1 | Δ B³ precision | Δ Unweighted unhappiness |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sections = [("pooled", report["pooled"]), *report["bands"].items()]
    for scope, section in sections:
        b3 = section["b3_repeated"]["delta_pts"]
        author = section["author"]
        bounds = paired.get(scope, {}).get("ci95_pts")
        interval = f"[{_pts(bounds[0])}, {_pts(bounds[1])}]" if bounds else "n/a"
        drift = section["cluster_drift_pct"]
        drift_text = f"{drift:+.2f}%" if drift is not None else "n/a"
        lines.append(
            f"| {scope} | {section['blocks']} | {_pts(author['delta_log1p_unhappiness_pts'])} | {interval} | "
            f"{drift_text} | {_pts(b3['b3_f1'])} | {_pts(b3['b3_precision'])} | "
            f"{_pts(author['delta_unhappiness_pts'])} |"
        )
    lines += ["", *(f"- {flag}" for flag in report["flags"])]
    if paired:
        lines += [
            "",
            "The effective block count reflects how concentrated the author weights are.",
            "",
            "| Scope | Scored / total blocks | Effective blocks | Largest weight | Gold mentions | "
            "Authors | Incumbent U_log1p | Candidate U_log1p |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for scope, section in sections:
            if scope not in paired:
                continue
            row = paired[scope]
            share = row["max_weight_share"]
            weight = f"{share:.1%}" if share is not None else "n/a"
            levels = [row[side]["u_pts"] for side in ("reference", "candidate")]
            old, new = (f"{value:.3f}" if value is not None else "n/a" for value in levels)
            lines.append(
                f"| {scope} | {row['scored_blocks']} / {section['blocks']} | {row['effective_blocks']:.1f} | "
                f"{weight} | {row['candidate']['mentions']} | {row['candidate']['authors']} | {old} | {new} |"
            )
    if paired and "arms" not in report:
        notes = [f"{k} is unmeasured" for k in report["paired"]["unmeasured_upgrade_scopes"]]
        for scope in ("pooled", *UPGRADE_SLICES):
            if scope not in paired:
                continue
            row = paired[scope]
            if scope != "pooled" and row["over_3pct_drift"]:
                notes.append(f"{scope} cluster count changed by {row['cluster_drift_pct']:+.2f}%")
            for key in row["over_10pct_increase"]:
                notes.append(f"{scope} {key} rose from {row['reference'][key]} to {row['candidate'][key]}")
        if notes:
            lines += [
                "",
                "**Additional diagnostics**",
                "",
                "Apply the upgrade limits only after verifying that the cluster counts were matched.",
                "",
                *(f"- {note}" for note in notes),
            ]
    lines += [
        "",
        "| Scope | Signatures | Clusters cand / inc | Δ Author F1 | Δ B³ F1 incl. singletons | "
        "Joined pairs | Split pairs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for scope, section in sections:
        lines.append(
            f"| {scope} | {section['signatures']} | "
            f"{section['candidate_clusters']} / {section['incumbent_clusters']} | "
            f"{_pts(section['author']['delta_author_f1_pts'])} | "
            f"{_pts(section['b3_with_singletons']['delta_pts']['b3_f1'])} | "
            f"{section['new_join_pairs']} | {section['new_split_pairs']} |"
        )
    if breaks := report.get("severe_career_breaks"):
        lines += [
            "",
            f"Severe career breaks (>={breaks['min_mentions']} Gold mentions, >={breaks['min_share_drop_pts']} pts "
            f"main-cluster share drop; {breaks['sizeable_authors']} sizeable authors): "
            f"{breaks['created']} created vs {breaks['repaired']} repaired "
            f"(>=50 mentions: {breaks['created_ge50']} created vs {breaks['repaired_ge50']} repaired).",
        ]
    if inc := report.get("incremental"):
        if inc.get("views"):
            lines += [
                "",
                "Incremental linking (natural arrivals)",
                "",
                "| View | Queries | Link rate (inc -> cand) | Δ Link rate | New profiles (inc -> cand) | "
                "Gold recall (inc -> cand) | Gold false links (inc -> cand) |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for view, row in inc["views"].items():
                lr = (
                    f"{row['incumbent_link_rate']:.1%} -> {row['candidate_link_rate']:.1%}"
                    if row["candidate_link_rate"] is not None and row["incumbent_link_rate"] is not None
                    else "n/a"
                )
                rec = (
                    f"{row['incumbent_gold_recall']:.1%} -> {row['candidate_gold_recall']:.1%}"
                    if row["candidate_gold_recall"] is not None and row["incumbent_gold_recall"] is not None
                    else "n/a"
                )
                lines.append(
                    f"| {view} | {row['queries']} | {lr} | {_pts(row['delta_link_rate_pts'])} | "
                    f"{row['incumbent_new_profiles']} -> {row['candidate_new_profiles']} | "
                    f"{rec} | {row['incumbent_gold_false_links']} -> {row['candidate_gold_false_links']} |"
                )
    for name in ("joins", "splits"):
        if not report[f"top_{name}"]:
            continue
        lines += [
            "",
            f"Displayed {name}",
            "",
            "| Block | Fragments | Pairs | Flagged | Distinct gold | Samples |",
            "|---|---:|---:|---|---|---|",
        ]
        for event in report[f"top_{name}"]:
            lines.append(
                f"| {event['block']} | {event['fragment_sizes'][0]} x {event['fragment_sizes'][1]} | "
                f"{event['new_pairs']} | {'yes' if event['flagged'] else 'no'} | "
                f"{'yes' if event['distinct_gold_orcids'] else 'no'} | {event['sample_signature_ids']} |"
            )
    return "\n".join(lines)


def role_files(
    path: Path,
    ledger: IdentityLedger,
    role: str,
    *,
    replay: dict[str, Any] | None = None,
    require_binding: bool = False,
) -> dict[str, Path]:
    """Check the frozen population and file digests before reading any assignments.

    Args:
        path: An assignment directory or manifest.
        ledger: The frozen identity ledger.
        role: The frozen role the assignments must cover.
        replay: An already read replay manifest for ``path``.
        require_binding: Reject a bare directory or a manifest without a role binding, so that only
            ORCID-hidden assignments of this ledger can serve as a reference.

    Returns:
        The assignment file for each block of the role.

    Raises:
        ValueError: The assignments do not cover the role, or their binding or digests do not match.
    """
    manifest = replay
    if manifest is None:
        manifest = read_json_object(path) if path.is_file() else {}
    files = _assignment_files(path, manifest)
    if files.keys() != set(ledger.role_blocks(role)):
        raise ValueError(f"Assignments must cover exactly the frozen {role} blocks")
    if require_binding and "role" not in manifest:
        raise ValueError("Use an ORCID-hidden assignment manifest bound to this ledger and role")
    if "role" in manifest:
        if (
            manifest["role"] != role
            or not manifest.get("orcid_hidden")
            or any(manifest.get(k) != v for k, v in ledger.bindings.items())
        ):
            raise ValueError("Assignment archive does not match the frozen role, masking or ledger")
        for block, file in files.items():
            digest = (
                manifest["blocks"][block]["assignments_sha256"]
                if manifest.get("kind") == "natural"
                else manifest["sha256"][block]
            )
            if sha256_file(file) != digest:
                raise ValueError(f"Assignment digest mismatch for {block!r}")
    return files


def _inference_budget(candidate: dict[str, Any], incumbent: dict[str, Any]) -> dict[str, Any]:
    """Compare median whole-workload times after pairing requests and excluding capture overhead."""
    settings = candidate.get("timing")
    if not settings or settings != incumbent.get("timing"):
        raise ValueError("Use timed development replays with the same runs, thread count and memory limit")

    def totals(replay: dict[str, Any]) -> dict[str, Any]:
        blocks = []
        for block in replay["blocks"].values():
            timing = block["timing"]
            incremental = timing["incremental_ns"]
            if any(t <= 0 for t in timing["full_ns"]) or (
                any(t <= 0 for t in incremental) if block["queries"] else any(incremental)
            ):
                raise ValueError("Only blocks without arrivals can have zero incremental time")
            blocks.append(timing)
        full = [sum(row) for row in zip(*(b["full_ns"] for b in blocks), strict=True)]
        incremental = [sum(row) for row in zip(*(b["incremental_ns"] for b in blocks), strict=True)]
        combined = [a + b for a, b in zip(full, incremental, strict=True)]
        if len(combined) != settings["runs"] or not combined:
            raise ValueError("Each run needs complete full and incremental prediction times")
        return {"full_ns": full, "incremental_ns": incremental, "median_total_ns": median(combined)}

    new, old = totals(candidate), totals(incumbent)
    after, before = new["median_total_ns"], old["median_total_ns"]
    return {
        **settings,
        "candidate": new,
        "incumbent": old,
        "change_pct": 100 * (after - before) / before,
        "passed": after * 10 <= before * 11,
    }


def read_pair(
    ledger: IdentityLedger, role: str, candidate: Path, incumbent: Path, *, diagnostic: bool = False
) -> tuple[Assignments, Assignments, dict[str, Any]]:
    """Use paired production replays for release work. Only development diagnostics accept bare partitions."""
    provenance: dict[str, Any] = {**ledger.bindings, "role": role}
    first, second, arms = paired_replays(ledger, role, candidate, incumbent, diagnostic=diagnostic)
    left = role_files(candidate, ledger, role, replay=first)
    right = role_files(incumbent, ledger, role, replay=second)
    if arms:
        provenance.update(
            arms=arms,
            batching_threshold=first["batching_threshold"],
            development_sha256=first.get("development_sha256"),
        )
        if "timing" in first or "timing" in second:
            provenance["inference"] = _inference_budget(first, second)
        if "incremental_summary" in first and "incremental_summary" in second:
            provenance["incremental"] = _incremental_comparison(
                first["incremental_summary"], second["incremental_summary"]
            )
    new, old = read_assignments(left), read_assignments(right)
    require_same_signatures(new, old)
    return new, old, provenance


def _permitted_titles(directory: Path, allowed: frozenset[str]) -> set[str]:
    """Count only titles on the explicit sharing list, independently of training permissions."""
    manifest = directory / "manifest.json"
    data = read_json_object(manifest)
    path = resolved_manifest_artifact_path(manifest, data["paths"]["papers"], key="papers")
    if sha256_file(path) != data["files"]["papers"]["sha256"]:
        raise ValueError(f"Paper table differs from the intake manifest in {directory}")
    with pa.memory_map(str(path), "r") as source:
        papers = pa.ipc.open_file(source).read_all().select(["paper_id", "title"])
        return {
            pid
            for pid, title in zip(papers["paper_id"].to_pylist(), papers["title"].to_pylist(), strict=True)
            if pid in allowed and title and title.strip()
        }


def _emit(text: str) -> None:
    # A redirected Windows stream uses the ANSI code page, which cannot encode the card's symbols.
    sys.stdout.flush()
    sys.stdout.buffer.write(f"{text}\n".encode())
    sys.stdout.buffer.flush()


def main(argv: list[str] | None = None) -> None:
    """Rehearse or apply the fixed card and optionally freeze a blind development draw."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--incumbent", type=Path, required=True)
    parser.add_argument("--identity-evidence", type=Path, required=True)
    parser.add_argument("--block-role-assignments", type=Path, required=True)
    parser.add_argument("--role", choices=ALLOWED_ROLES, required=True)
    parser.add_argument("--top", type=int, default=20, help="Display limit only.")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--draw", type=Path, help="Freeze the ordinary blind sample on dev_test.")
    parser.add_argument("--shareable-papers", type=Path, help="Paper ID allowlist for private title coverage counts.")
    parser.add_argument("--require-timing", action="store_true", help="Require the development upgrade time check.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.draw and args.role != "dev_test":
        parser.error("Ordinary blind draws are restricted to dev_test")
    if args.require_timing and args.role != "dev_test":
        parser.error("Measure inference only on dev_test")
    if args.output_json.exists() or (args.draw and args.draw.exists()):
        raise FileExistsError("Use fresh report and draw paths")
    ledger = load_identity_ledger(args.identity_evidence, load_block_roles(args.block_role_assignments))
    candidate, incumbent, provenance = read_pair(
        ledger, args.role, args.candidate, args.incumbent, diagnostic=args.draw is None
    )
    if args.require_timing:
        if "inference" not in provenance:
            raise ValueError("The upgrade budget requires two replays with --timing-runs")
        if not any(provenance["inference"]["candidate"]["incremental_ns"]):
            raise ValueError("Include natural arrivals to measure incremental linking in the upgrade time check")
        if not any(len(block) > provenance["batching_threshold"] for block in candidate.values()):
            raise ValueError("Include a production request large enough to exercise the giant route")
    dirs = ledger.evidence.dataset_dirs(candidate.keys())
    gold, eligible = {}, {}
    allowed = load_paper_id_set(args.shareable_papers) if args.shareable_papers else None
    shareable_titles: dict[str, set[str]] = {}
    for block in sorted(candidate):
        view = ledger.for_block(block, dataset_dir=dirs[block])
        view.require_signatures(candidate[block])
        gold[block] = view.scored()
        if args.draw or allowed is not None:
            permitted = {sid for sid in view.rows if view.eligibility(sid).fit_ok}
            if args.draw:
                eligible[block] = permitted
            if allowed is not None:
                titled = _permitted_titles(dirs[block], allowed)
                shareable_titles[block] = {s for s in permitted if view.rows[s]["corpus_paper_id"] in titled}
    report = compare(
        candidate,
        incumbent,
        gold,
        top=args.top,
        dataset_dirs=dirs,
        strata=ledger.roles.block_strata,
        seed=args.seed,
        shareable_titles=shareable_titles if allowed is not None else None,
    )
    if args.shareable_papers:
        report["shareable_papers_sha256"] = sha256_file(args.shareable_papers)
    report.update(provenance)
    if inc := report.get("incremental"):
        report["flags"].extend(inc.get("warnings", []))
    if "inference" in report and not report["inference"]["passed"]:
        failure = "End-to-end inference exceeded the 10% upgrade budget"
        report["flags"].append(failure)
        report["card_failures"].append(failure)
    missing = [name for name, row in report["bands"].items() if not row["blocks"]]
    report["unmeasured_bands"] = missing
    if missing:
        report["flags"].append(f"No blocks in required size bands {missing}")
    pooled = report["paired"]["scopes"]["pooled"]
    interval = pooled["ci95_pts"]
    report["improvement_established"] = interval is not None and interval[1] < 0
    if report["card_failures"]:
        report["status"] = "STOP" if args.role == "final_test" else "HOLD"
    elif missing:
        report["status"] = "HOLD"
    elif report["required_audits"] or (pooled["delta_u_pts"] or 0) > 0:
        report["status"] = "REVIEW"
    else:
        report["status"] = "Card clear, pending independent checks"
    if args.draw:
        draw = draw_changes(candidate, incumbent, gold, eligible, seed=args.seed, event_reviews=report["count_reviews"])
        write_fresh_json(args.draw, draw | provenance, private=True)
        report["blind_draw_sha256"] = sha256_file(args.draw)
        report["ordinary_changes"] = draw["cells"]
    write_fresh_json(args.output_json, report, private=True)
    _emit(render_markdown(report))
    if args.require_timing and (not report["inference"]["passed"] or missing):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
