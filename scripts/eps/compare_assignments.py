"""Score a candidate's full-block assignments against an incumbent's on the same blocks and gold.

The scorecard has four rows, pooled and per freeze size band: full-block cluster count drift,
mention-weighted ORCID B3, author unhappiness (with author-weighted B3 F1 alongside), and a census
of large newly joined fragments.
Deltas are candidate minus incumbent in percentage points (+0.30 pts = +0.003 raw).
"""

from __future__ import annotations

import argparse
import heapq
import json
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from s2and.metrics import author_b3_metrics, author_b3_sums
from scripts.intake.build_freeze_input import size_band

BANDS = ("<=1000", "1001-15000", ">15000")
SIDES = ("candidate", "incumbent")
VIEWS = ("repeated", "with_singletons")
ALLOWED_ROLES = ("eps_cal", "dev_test", "final_test")
METADATA_JSON_FILES = frozenset({"plan.json", "summary.json", "manifest.json"})
B3_KEYS = ("b3_precision", "b3_recall", "b3_f1")
AUTHOR_KEYS = (
    "author_precision",
    "author_recall",
    "author_f1",
    "author_unhappiness",
    "author_mixed",
    "author_split",
    "log1p_author_unhappiness",
    "log1p_author_mixed",
    "log1p_author_split",
    "clean_author_rate",
    "swallowed_author_rate",
    "singleton_swallowed_rate",
    "mentions",
    "authors",
    "multi_authors",
    "singleton_authors",
)
# Pre-registered release bars, in points except the cluster drift percentage.
BARS = {
    "pooled_b3_f1_pts": -0.30,
    "pooled_b3_precision_pts": -0.10,
    "band_b3_f1_pts": -1.0,
    "pooled_unhappiness_pts": 0.30,
    "band_unhappiness_pts": 1.0,
    "cluster_drift_pct": 2.0,
}
Assignments = dict[str, dict[str, str]]
# (new pairs, sequence, block, larger fragment, smaller fragment)
Join = tuple[int, int, str, list[str], list[str]]


def read_assignments(path: Path) -> Assignments:
    """Read per-block ``{signature_id: cluster_id}`` maps.

    Args:
        path: A directory of ``<block>.json`` or ``<block>.parquet`` files (``signature_id`` and
            ``cluster_id`` columns), or a JSON manifest ``{"blocks": {block: file}}`` with files
            relative to the manifest.

    Returns:
        Signature-to-cluster maps keyed by block.
    """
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
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or not isinstance(manifest.get("blocks"), dict):
            raise ValueError(f"Expected a directory or a {{'blocks': {{block: file}}}} manifest: {path}")
        files = {str(block): path.parent / str(file) for block, file in manifest["blocks"].items()}
    return {block: _read_block_file(file) for block, file in files.items()}


def _read_block_file(path: Path) -> dict[str, str]:
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path, columns=["signature_id", "cluster_id"])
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


def _joins(candidate: Mapping[str, str], incumbent: Mapping[str, str]) -> tuple[int, list[tuple[int, list[list[str]]]]]:
    """Return the block's newly joined pair count and, per candidate cluster, (cluster_new_pairs, fragments)."""
    fragments: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for signature, cluster in candidate.items():
        fragments[cluster][incumbent[signature]].append(signature)
    new_pairs = 0
    joined: list[tuple[int, list[list[str]]]] = []
    for parts in fragments.values():
        sizes = [len(members) for members in parts.values()]
        cluster_pairs = (sum(sizes) ** 2 - sum(size * size for size in sizes)) // 2
        new_pairs += cluster_pairs
        if len(parts) > 1:
            joined.append((cluster_pairs, sorted(parts.values(), key=len, reverse=True)))
    return new_pairs, joined


def _event(
    block: str,
    left: list[str],
    right: list[str],
    gold: Mapping[str, str],
    threshold: int,
    min_fragment_size: int,
) -> dict[str, Any]:
    left_orcids = sorted({gold[signature] for signature in left if signature in gold})
    right_orcids = sorted({gold[signature] for signature in right if signature in gold})
    pairs = len(left) * len(right)
    return {
        "block": block,
        "fragment_sizes": [len(left), len(right)],
        "new_pairs": pairs,
        "flagged": pairs > threshold and min(len(left), len(right)) >= min_fragment_size,
        "distinct_gold_orcids": any(a != b for a in left_orcids for b in right_orcids),
        "gold_orcids": [left_orcids, right_orcids],
        "sample_signature_ids": [sorted(left)[:3], sorted(right)[:3]],
    }


def _rates(sums: Mapping[str, float]) -> dict[str, float] | None:
    return author_b3_metrics(sums, mixed_weight=2.0) if sums.get("authors") else None


def _section(row: Mapping[str, int], sums: Mapping[tuple[str, str], Counter]) -> dict[str, Any]:
    rates = {(side, view): _rates(sums[(side, view)]) for side in SIDES for view in VIEWS}

    def delta(view: str, key: str) -> float | None:
        candidate, incumbent = rates[("candidate", view)], rates[("incumbent", view)]
        return None if candidate is None or incumbent is None else 100 * (candidate[key] - incumbent[key])

    def pick(side: str, view: str, keys: tuple[str, ...]) -> dict[str, float] | None:
        values = rates[(side, view)]
        return None if values is None else {key: values[key] for key in keys}

    section: dict[str, Any] = dict(row)
    clusters = row["incumbent_clusters"]
    section["cluster_drift_pct"] = 100 * (row["candidate_clusters"] / clusters - 1) if clusters else None
    for side in SIDES:
        section[f"{side}_gold_clusters"] = int(sums[(side, "with_singletons")]["clusters"])
    for view in VIEWS:
        b3: dict[str, Any] = {side: pick(side, view, B3_KEYS) for side in SIDES}
        section[f"b3_{view}"] = b3 | {"delta_pts": {key: delta(view, key) for key in B3_KEYS}}
    author: dict[str, Any] = {side: pick(side, "with_singletons", AUTHOR_KEYS) for side in SIDES}
    section["author"] = author | {
        "delta_unhappiness_pts": delta("with_singletons", "author_unhappiness"),
        "delta_log1p_unhappiness_pts": delta("with_singletons", "log1p_author_unhappiness"),
        "delta_author_f1_pts": delta("with_singletons", "author_f1"),
    }
    return section


def _flags(
    sections: Mapping[str, Mapping[str, Any]],
    large: int,
    snowballs: int,
    conflicts: int,
    threshold: int,
    min_fragment_size: int,
) -> list[str]:
    flags = []
    drift_pct_limit = int(BARS["cluster_drift_pct"])
    for scope, section in sections.items():
        inc_clusters = section["incumbent_clusters"]
        cand_clusters = section["candidate_clusters"]
        drift = section["cluster_drift_pct"]
        # Exact integer comparison prevents floating-point noise from tripping exact ±2.00% drift.
        if inc_clusters and abs(cand_clusters - inc_clusters) * 100 > drift_pct_limit * inc_clusters:
            flags.append(f"{scope}: cluster count drifted {drift:+.2f}%; blind-judge the marginal merges")
        f1 = section["b3_repeated"]["delta_pts"]["b3_f1"]
        unhappiness = section["author"]["delta_unhappiness_pts"]
        f1_bar, unhappiness_bar = (
            (BARS["pooled_b3_f1_pts"], BARS["pooled_unhappiness_pts"])
            if scope == "pooled"
            else (BARS["band_b3_f1_pts"], BARS["band_unhappiness_pts"])
        )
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
    if large:
        flags.append(
            f"{large} new joins exceed {threshold} new pairs (min fragment >= {min_fragment_size}); audit each join"
        )
    if snowballs:
        flags.append(
            f"{snowballs} snowball clusters exceed {threshold} total new pairs "
            f"(non-largest >= {min_fragment_size}); audit each cluster"
        )
    if conflicts:
        flags.append(f"{conflicts} listed joins merge distinct gold ORCIDs")
    return flags


def compare(
    candidate: Assignments,
    incumbent: Assignments,
    gold: Mapping[str, Mapping[str, str]],
    *,
    requests: Mapping[str, set[str]] | None = None,
    expected_blocks: set[str] | None = None,
    large_merge_pairs: int = 5000,
    min_fragment_size: int = 20,
    top: int = 20,
) -> dict[str, Any]:
    """Build the four-row scorecard.

    Args:
        candidate: Candidate assignments by block.
        incumbent: Incumbent assignments by block, on the same signatures.
        gold: Score-eligible ``{signature_id: orcid}`` by block; blocks without gold still count.
        requests: Optional full request signature IDs by block, checked against both sides.
        expected_blocks: Optional frozen block set that candidate/incumbent must match exactly.
        large_merge_pairs: Flag a join (or snowball cluster) with more new pairs than this.
        min_fragment_size: Minimum smaller-fragment size (or non-largest snowball mass) to flag.
        top: Number of largest joins to list.

    Returns:
        The pooled and per-band scorecard, the join census, and the failed bars.
    """
    if top < 1 or large_merge_pairs < 0 or min_fragment_size < 1:
        raise ValueError("top and min_fragment_size must be positive and large_merge_pairs non-negative")
    require_same_signatures(candidate, incumbent, requests, expected_blocks=expected_blocks)
    keys = ("blocks", "signatures", "candidate_clusters", "incumbent_clusters", "new_join_pairs")
    rows = {scope: dict.fromkeys(keys, 0) for scope in ("pooled", *BANDS)}
    sums: dict[str, dict[tuple[str, str], Counter]] = {scope: defaultdict(Counter) for scope in rows}
    top_heap: list[Join] = []
    large: list[Join] = []
    snowball_merges: list[dict[str, Any]] = []
    sequence = 0
    for block in sorted(candidate):
        block_gold = gold.get(block, {})
        labels = {signature: orcid for signature, orcid in block_gold.items() if signature in candidate[block]}
        counts = Counter(labels.values())
        # Authors are block-local, so pooled sums never join two blocks' identities.
        references = {
            "with_singletons": {signature: (block, orcid) for signature, orcid in labels.items()},
            "repeated": {signature: (block, orcid) for signature, orcid in labels.items() if counts[orcid] >= 2},
        }
        block_sums = {
            (side, view): author_b3_sums(reference, assignments)
            for side, assignments in (("candidate", candidate[block]), ("incumbent", incumbent[block]))
            for view, reference in references.items()
        }
        new_pairs, joined = _joins(candidate[block], incumbent[block])
        for scope in ("pooled", size_band(len(candidate[block]))):
            row = rows[scope]
            row["blocks"] += 1
            row["signatures"] += len(candidate[block])
            row["candidate_clusters"] += len(set(candidate[block].values()))
            row["incumbent_clusters"] += len(set(incumbent[block].values()))
            row["new_join_pairs"] += new_pairs
            for key_sv, values in block_sums.items():
                sums[scope][key_sv].update(values)
        for cluster_pairs, fragments in joined:
            n_frags = len(fragments)
            cluster_has_large_pair = False
            for i in range(n_frags - 1):
                left = fragments[i]
                left_len = len(left)
                for j in range(i + 1, n_frags):
                    right = fragments[j]
                    right_len = len(right)
                    pairs = left_len * right_len
                    floor = top_heap[0][0] if len(top_heap) == top else 0
                    # Fragments are sorted descending by size, so later pairs in this row are no larger.
                    if pairs <= min(floor, large_merge_pairs):
                        break
                    is_large = pairs > large_merge_pairs and right_len >= min_fragment_size
                    if not is_large and len(top_heap) == top and pairs <= floor:
                        continue
                    # A falling sequence number keeps the earlier block on ties.
                    sequence -= 1
                    item = (pairs, sequence, block, left, right)
                    if is_large:
                        large.append(item)
                        cluster_has_large_pair = True
                    if len(top_heap) < top:
                        heapq.heappush(top_heap, item)
                    elif pairs > floor:
                        heapq.heapreplace(top_heap, item)
            total_size = sum(len(fragment) for fragment in fragments)
            non_largest = total_size - len(fragments[0])
            if not cluster_has_large_pair and cluster_pairs > large_merge_pairs and non_largest >= min_fragment_size:
                cluster_orcids = sorted(
                    {block_gold[sig] for fragment in fragments for sig in fragment if sig in block_gold}
                )
                snowball_merges.append(
                    {
                        "block": block,
                        "cluster_size": total_size,
                        "fragment_count": n_frags,
                        "top_fragment_sizes": [len(fragment) for fragment in fragments[:5]],
                        "new_pairs": cluster_pairs,
                        "distinct_gold_orcids": len(cluster_orcids) >= 2,
                        "gold_orcids": cluster_orcids[:10],
                    }
                )
    snowball_merges.sort(key=lambda entry: (-entry["new_pairs"], entry["block"]))
    sections = {scope: _section(row, sums[scope]) for scope, row in rows.items()}
    listed = {item[1]: item for item in [*top_heap, *large]}
    events = {
        key: _event(block, left, right, gold.get(block, {}), large_merge_pairs, min_fragment_size)
        for key, (_, _, block, left, right) in listed.items()
    }

    def records(items: list[Join]) -> list[dict[str, Any]]:
        return [events[item[1]] for item in sorted(items, reverse=True)]

    conflicts = sum(event["distinct_gold_orcids"] for event in events.values()) + sum(
        entry["distinct_gold_orcids"] for entry in snowball_merges
    )
    return {
        "units": "deltas are candidate minus incumbent in percentage points; +0.30 pts = +0.003 raw",
        "bars": BARS,
        "large_merge_pairs": large_merge_pairs,
        "min_fragment_size": min_fragment_size,
        "pooled": sections["pooled"],
        "bands": {band: sections[band] for band in BANDS},
        "top_joins": records(top_heap),
        "large_joins": records(large),
        "snowball_merges": snowball_merges,
        "flags": _flags(sections, len(large), len(snowball_merges), conflicts, large_merge_pairs, min_fragment_size),
    }


def _pts(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.2f}"


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render the scorecard as Markdown tables."""
    lines = [
        f"Units: {report['units']}.",
        "",
        "| Scope | Blocks | Signatures | Clusters cand / inc | Drift % | B3 F1 | B3 P | B3 R | "
        "Singleton B3 F1 | Author F1 | U_log1p | Unhappiness cand / inc | Unhappiness | New join pairs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scope, section in [("pooled", report["pooled"]), *report["bands"].items()]:
        b3 = section["b3_repeated"]["delta_pts"]
        author = section["author"]
        levels = " / ".join(
            "n/a" if author[side] is None else f"{100 * author[side]['author_unhappiness']:.2f}" for side in SIDES
        )
        lines.append(
            f"| {scope} | {section['blocks']} | {section['signatures']} | "
            f"{section['candidate_clusters']} / {section['incumbent_clusters']} | "
            f"{_pts(section['cluster_drift_pct'])} | {_pts(b3['b3_f1'])} | {_pts(b3['b3_precision'])} | "
            f"{_pts(b3['b3_recall'])} | {_pts(section['b3_with_singletons']['delta_pts']['b3_f1'])} | "
            f"{_pts(author.get('delta_author_f1_pts'))} | {_pts(author.get('delta_log1p_unhappiness_pts'))} | "
            f"{levels} | {_pts(author['delta_unhappiness_pts'])} | "
            f"{section['new_join_pairs']} |"
        )
    lines += ["", "| Block | Fragments | New pairs | Large | Distinct gold | Samples |", "|---|---:|---:|---|---|---|"]
    for event in report["top_joins"]:
        lines.append(
            f"| {event['block']} | {event['fragment_sizes'][0]} x {event['fragment_sizes'][1]} | "
            f"{event['new_pairs']} | {'yes' if event['flagged'] else 'no'} | "
            f"{'yes' if event['distinct_gold_orcids'] else 'no'} | {event['sample_signature_ids']} |"
        )
    lines += ["", *(f"- FLAG {flag}" for flag in report["flags"])] if report["flags"] else ["", "- No bar failed."]
    return "\n".join(lines)


def _gold(
    args: argparse.Namespace,
    candidate: Assignments,
    arrow_dirs: Mapping[str, Path],
    roles: Any | None,
) -> dict[str, dict[str, str]]:
    """Read score-eligible gold per block; the ledger also checks each block's full signature population."""
    from scripts.common.orcid_references import EXCLUDED_ORCID_GROUPS
    from scripts.eps.orcid_b3 import load_external_reference_labels

    if args.external_labels is not None:
        gold: dict[str, dict[str, str]] = {}
        for block, assignments in candidate.items():
            if roles is not None and args.role is not None and roles.role_for(block) != args.role:
                raise ValueError(f"Block {block!r} is outside role {args.role!r}")
            raw_labels = load_external_reference_labels(args.external_labels, dataset=block)
            if unmatched := sorted(raw_labels.keys() - assignments.keys()):
                raise ValueError(
                    f"Unmatched external ORCID labels for {block!r}: {len(unmatched)} unmatched, e.g. {unmatched[:3]}"
                )
            # The loader already normalizes ORCIDs and drops empty labels.
            gold[block] = {
                signature_id: orcid
                for signature_id, orcid in raw_labels.items()
                if orcid not in EXCLUDED_ORCID_GROUPS and (roles is None or roles.scores(block, orcid))
            }
        return gold
    from scripts.common.identity_ledger import load_identity_ledger

    assert roles is not None
    ledger = load_identity_ledger(args.identity_evidence, roles)
    gold = {}
    for block, assignments in candidate.items():
        if args.role is not None and roles.role_for(block) != args.role:
            raise ValueError(f"Block {block!r} is outside role {args.role!r}")
        eligibility = ledger.for_block(block, dataset_dir=arrow_dirs.get(block))
        eligibility.require_signatures(assignments)
        gold[block] = eligibility.scored()
    return gold


def main(argv: list[str] | None = None) -> None:
    """Run the comparison CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True, help="Candidate assignment directory or manifest.")
    parser.add_argument("--incumbent", type=Path, required=True, help="Incumbent assignment directory or manifest.")
    gold = parser.add_mutually_exclusive_group(required=True)
    gold.add_argument("--identity-evidence", type=Path, help="Identity ledger; needs --block-role-assignments.")
    gold.add_argument("--external-labels", type=Path, help="Parquet of signature_id, orcid[, dataset].")
    parser.add_argument("--block-role-assignments", type=Path)
    parser.add_argument(
        "--role",
        choices=ALLOWED_ROLES,
        help="Require assignments to match every frozen block holding this role (needs --block-role-assignments).",
    )
    parser.add_argument("--arrow-root", type=Path, help="Arrow collection; checks each block's full request IDs.")
    parser.add_argument("--large-merge-pairs", type=int, default=5000)
    parser.add_argument("--min-fragment-size", type=int, default=20)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args(argv)
    if args.identity_evidence is not None and args.block_role_assignments is None:
        parser.error("--identity-evidence requires --block-role-assignments")
    if args.role is not None and args.block_role_assignments is None:
        parser.error("--role requires --block-role-assignments")
    roles = None
    expected_blocks: set[str] | None = None
    if args.block_role_assignments is not None:
        from scripts.common.block_roles import load_block_roles

        roles = load_block_roles(args.block_role_assignments)
        if args.role is not None:
            expected_blocks = {block for block, assigned in roles.block_to_role.items() if assigned == args.role}
    candidate = read_assignments(args.candidate)
    incumbent = read_assignments(args.incumbent)
    requests = None
    arrow_dirs: dict[str, Path] = {}
    if args.arrow_root is not None:
        from s2and.arrow_inputs import ArrowDataset
        from s2and.feature_port import read_arrow_signature_ids
        from scripts.eps.sweep_curves import arrow_dataset_dir

        blocks_to_check = expected_blocks if expected_blocks is not None else set(candidate)
        requests = {}
        for block in sorted(blocks_to_check):
            arrow_dirs[block] = arrow_dataset_dir(args.arrow_root.resolve(), block)
            with ArrowDataset.open(arrow_dirs[block]) as arrow:
                requests[block] = read_arrow_signature_ids(arrow)
    report = compare(
        candidate,
        incumbent,
        _gold(args, candidate, arrow_dirs, roles),
        requests=requests,
        expected_blocks=expected_blocks,
        large_merge_pairs=args.large_merge_pairs,
        min_fragment_size=args.min_fragment_size,
        top=args.top,
    )
    if args.output_json is not None:
        args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(render_markdown(report))


if __name__ == "__main__":
    main()
