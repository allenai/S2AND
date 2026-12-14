"""Rebind historical review cases for private gathering and eligible development. Never assign training labels."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from s2and._atomic_io import replace_json
from s2and._sha256 import sha256_file
from s2and.text import canonicalize_name_text
from scripts.common.arrow_roots import generic_dataset_manifests, read_json_object
from scripts.common.block_roles import PERMANENT_EXCLUDED_BLOCKS, normalize_block_key
from scripts.common.identity_ledger import BlockEligibility, IdentityLedger
from scripts.intake._release_export import local_path
from scripts.intake.attach_manual_labels import (
    NameKey,
    Resolution,
    _arrow_rows,
    _author_name_keys,
    _resolve_anchor,
)
from scripts.intake.build_freeze_input import _read_origins, _source_splits

_BANDS = ("<=1000", "1001-6000", "6001-15000", ">15000")
# Anchor-mention benchmark answers. They never enter historical diagnostics, coverage or fitting views.
ANCHOR_STUDY = "anchor_v1"


def _size_band(count: int) -> str:
    return _BANDS[sum(count > n for n in (1000, 6000, 15000))]


def _slots(
    root: Path,
    papers: set[str],
) -> tuple[dict[str, dict[tuple[int, str], set[NameKey]]], dict[str, dict[int, set[str]]]]:
    """Index a request's signatures and competing byline slots for the named papers only."""
    manifest = read_json_object(root / "manifest.json")
    for key in ("signatures", "paper_authors"):
        if sha256_file(root / f"{key}.arrow") != manifest["files"][key]["sha256"]:
            raise ValueError(f"Request {key} digest mismatch for {root.name!r}")
    signatures: dict[str, dict[tuple[int, str], set[NameKey]]] = defaultdict(dict)
    columns = ["paper_id", "signature_id", "author_position", "author_first", "author_last"]
    for sig in _arrow_rows(root / "signatures.arrow", columns, "paper_id", papers):
        signatures[sig["paper_id"]][sig["author_position"], sig["signature_id"]] = _author_name_keys(
            sig["author_first"], sig["author_last"]
        )
    others: dict[str, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
    for author in _arrow_rows(
        root / "paper_authors.arrow", ["paper_id", "position", "author_name"], "paper_id", papers
    ):
        others[author["paper_id"]][author["position"]].add(canonicalize_name_text(author["author_name"]))
    for paper, slots in signatures.items():
        for (pos, _), keys in slots.items():
            if keys:
                others[paper].pop(pos, None)
    return signatures, others


def reviewed_errors(snapshot: Path, reviews: list[dict[str, Any]]) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Bind confirmed exclusions before freezing roles, even when production IDs change."""
    manifests = {normalize_block_key(name): path for name, path in generic_dataset_manifests(snapshot).items()}
    by_block: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts: Counter[str] = Counter()
    for row in reviews:
        block = normalize_block_key(row["author_block"])
        if block in manifests:
            by_block[block].append(row)
        else:
            counts["block_absent"] += 1
    result: dict[str, list[str]] = {}
    for block, rows in by_block.items():
        papers = {str(row["paper_id"]) for row in rows}
        root = manifests[block].parent
        signatures, others = _slots(root, papers)
        resolved: set[str] = set()
        for row in rows:
            paper = str(row["paper_id"])
            if paper not in signatures:
                counts["paper_absent"] += 1
                continue
            status, current = _resolve_anchor(
                row["author_position"], row["author_first"], row["author_last"], signatures[paper], others[paper]
            )
            if current is None or current in resolved:
                raise ValueError(
                    f"Unresolved reviewed exclusion in {block!r} on paper {paper!r}. Review the author list."
                )
            resolved.add(current)
            counts[status] += 1
        if resolved:
            result[block] = sorted(resolved)
    return result, dict(counts)


def _case_anchors(block: str, path: Path, requested: set[str]) -> dict[str, dict[str, Any]]:
    columns = ["signature_id", "paper_id", "author_position", "author_block", "author_first", "author_last"]
    rows = _arrow_rows(path, columns, "signature_id", requested)
    anchors: dict[str, dict[str, Any]] = {}
    for row in rows:
        sid = row["signature_id"]
        if normalize_block_key(row["author_block"]) != block or sid in anchors:
            raise ValueError(f"Historical signature collision in {block!r}")
        anchors[sid] = {
            "corpus_paper_id": str(row["paper_id"]),
            "position": row["author_position"],
            "first": row["author_first"],
            "last": row["author_last"],
            "anchor_status": "anchored",
        }
    if anchors.keys() != requested:
        raise ValueError(f"Incomplete author records in {block!r}")
    return anchors


def _matches(
    labels: Path,
    block: str,
    directory: Path,
    rows: list[dict[str, Any]],
    sources: dict[str, Any],
    november: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Resolution]]:
    """Keep historical IDs scoped to their source until matching on the current byline."""
    required: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        required[row["source"]].update(row["ids"])
    anchors = {}
    for source, ids in required.items():
        if source == "november":
            anchors[source] = {sid: november[sid] for sid in ids if sid in november}
        else:
            # A shared file is valid only when overlapping source slots have identical anchors.
            index = sources.get(block)
            key = index.get(source) if isinstance(index, dict) else index
            if not key:
                raise ValueError(f"Missing historical author records for {source!r} in {block!r}")
            anchors[source] = _case_anchors(block, local_path(labels, key), ids)
    papers = {
        str(a["corpus_paper_id"])
        for group in anchors.values()
        for a in group.values()
        if a["anchor_status"] == "anchored"
    }
    if not papers:
        return {}
    signatures, others = _slots(directory, papers)
    result: dict[str, dict[str, Resolution]] = defaultdict(dict)
    for source, records in anchors.items():
        for sid, record in records.items():
            if record["anchor_status"] == "anchored":
                paper = str(record["corpus_paper_id"])
                result[source][sid] = _resolve_anchor(
                    record["position"],
                    record["first"],
                    record["last"],
                    signatures.get(paper, {}),
                    others.get(paper, {}),
                )
    return result


def _eligible_cases(
    rows: Iterable[dict[str, Any]],
    view: BlockEligibility | None,
    mappings: Mapping[str, Mapping[str, Resolution]],
    exclusions: Counter[str],
) -> list[dict[str, Any]]:
    """Drop entire incomplete scopes. Only direct questions are symmetric pair judgments."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        mapping = mappings.get(row["source"], {})
        matches = [mapping.get(sid, ("orphaned", None)) for sid in row["ids"]]
        ids = [sid for _, sid in matches if sid is not None]
        if len(ids) != len(matches) or not ids:
            exclusions["ambiguous" if any(s == "ambiguous" for s, _ in matches) else "unattached"] += 1
            continue
        if len(ids) != len(set(ids)) or (view is not None and any(not view.eligibility(sid).fit_ok for sid in ids)):
            exclusions["collapsed_or_ineligible"] += 1
            continue
        kind = row["kind"]
        if kind == "direct":
            if len(ids) != 2 or row["target"] or row["shown_count"]:
                raise ValueError("A direct judgment must contain exactly two original endpoints")
            key = (kind, *sorted(ids))
        elif kind in {"group", "shown_group"}:
            shown = row["shown_count"]
            if not 2 <= shown < len(ids) or set(row["target"]) != set(row["ids"][1:]):
                raise ValueError("Require the original displayed group and all target members")
            key = (kind, ids[0], tuple(sorted(ids[1 : shown + 1])), tuple(sorted(ids[1:])))
        else:
            # Historical link candidates, repairs and review events have distinct decision contexts.
            key = (kind, row["source"], row["reference"])
        groups[key].append(
            {
                "block": view.block if view else row["block"],
                "source": row["source"],
                "reference": row["reference"],
                "kind": kind,
                "ids": ids,
                "shifted": any(status == "shifted" for status, _ in matches),
                "answer": row["answer"],
            }
        )
    kept = []
    for group in groups.values():
        if len({item["answer"] for item in group}) > 1:
            exclusions["conflict"] += len(group)
            continue
        exclusions["duplicate"] += len(group) - 1
        item = group[0]
        del item["answer"]  # No verdicts in the snapshot or its coverage reports.
        kept.append(item)
    return kept


def attach_cases(labels: Path, ledger: IdentityLedger, output: Path) -> dict[str, Any]:
    """Index development-only attachments for later case review without exposing outcomes."""
    roles = ledger.roles
    blocks = {
        b for b, role in roles.block_to_role.items() if role != "final_test" and roles.source_splits[b] == "development"
    }
    return _case_index(labels, output, ledger.evidence.dataset_dirs(blocks), set(ledger.evidence.blocks), ledger=ledger)


def gather_cases(labels: Path, requests: Path, policy: Path, output: Path) -> dict[str, Any]:
    """Map historical questions without loading Gold outcomes or assigning any training or evaluation role."""
    dirs = {normalize_block_key(k): p.parent for k, p in generic_dataset_manifests(requests).items()}
    history = read_json_object(policy / "history.json")
    protected = set(PERMANENT_EXCLUDED_BLOCKS)
    protected.update(normalize_block_key(b) for b in history["promotion_blocks"])
    protected.update(
        normalize_block_key(b) for b, r in read_json_object(policy / "pins.json").items() if r == "final_test"
    )
    protected.update(
        normalize_block_key(b) for b in history["sources"].get("spent_pilot64_exclude_only", {}).get("blocks", [])
    )
    exposed = {normalize_block_key(b) for source in history["sources"].values() for b in source["blocks"]}
    # Already examined papers can be useful even when Gold has no entry for their block.
    splits = _source_splits(labels / "gold_orcid/v2/blocks.parquet", set(dirs), require_all=False)
    eligible = {
        b: p
        for b, p in dirs.items()
        if b not in protected and (splits.get(b) == "development" or (b not in splits and b in exposed))
    }
    return _case_index(
        labels / "judgments", output, eligible, set(dirs), origins=_read_origins(policy / "surname_origin.csv")
    )


def _case_index(
    labels: Path,
    output: Path,
    dirs: dict[str, Path],
    exported: set[str],
    *,
    ledger: IdentityLedger | None = None,
    origins: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    sources = read_json_object(labels / "source-signatures.json")
    cases: dict[str, list[dict[str, Any]]] = defaultdict(list)
    exclusions: Counter[str] = Counter()
    missing: dict[str, set[str]] = defaultdict(set)
    fields = ["block", "source", "kind", "reference", "ids", "target", "shown_count", "answer", "study"]
    included = pc.SetLookupOptions(pa.array(sorted(dirs), type=pa.string()))
    for batch in pq.ParquetFile(labels / "cases.parquet").iter_batches(
        batch_size=4096, columns=fields, use_threads=False
    ):
        study = pc.call_function("equal", [batch.column("study"), pa.scalar(ANCHOR_STUDY)])
        historical = batch.filter(pc.call_function("invert", [pc.fill_null(study, False)]))
        if benchmark_rows := batch.num_rows - historical.num_rows:
            exclusions["anchor_benchmark"] += benchmark_rows
        batch = historical
        allowed = pc.call_function("is_in", [batch.column("block")], options=included)
        for row in batch.filter(allowed).to_pylist():
            cases[row["block"]].append(row)
        # Count excluded records by source without materializing their IDs or answers.
        excluded = batch.select(["block", "source"]).filter(pc.call_function("invert", [allowed]))
        for row in excluded.to_pylist():
            if row["block"] not in exported:
                missing[row["source"]].add(row["block"])
                exclusions["missing_export"] += 1
            else:
                exclusions["outside_development" if ledger else "protected_or_unknown"] += 1
    columns = ["corpus_paper_id", "position", "first", "last", "anchor_status"]
    anchors = {
        f"{row['corpus_paper_id']}-{row['position']}": row
        for row in pq.read_table(labels / "november-anchors.parquet", columns=columns).to_pylist()
    }
    schema = pa.schema(
        [
            ("block", pa.string()),
            ("source", pa.string()),
            ("reference", pa.string()),
            ("kind", pa.string()),
            ("ids", pa.list_(pa.string())),
            ("shifted", pa.bool_()),
        ]
    )
    details = {}
    cells: dict[str, Counter[str]] = defaultdict(Counter)
    attached: Counter[str] = Counter()
    output.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(output / "case-links.parquet", schema, compression="zstd") as writer:
        for block, directory in sorted(dirs.items()):
            view = ledger.for_block(block, dataset_dir=directory) if ledger else None
            matches = _matches(labels, block, directory, cases[block], sources, anchors)
            kept = _eligible_cases(cases[block], view, matches, exclusions)
            if kept:
                writer.write_table(pa.Table.from_pylist(kept, schema=schema))
            attached.update(f"{row['source']}/{row['kind']}" for row in kept)
            if ledger and view:
                count = len(view.rows)
                origin = ledger.roles.block_strata[block].split("|", 1)[1]
                role = "pair_validation" if block in ledger.roles.pairwise_validation_blocks else view.role
                gold = len(view.scored())
            else:
                with pa.memory_map(str(directory / "signatures.arrow"), "r") as table:
                    count = pa.ipc.open_file(table).read_all().num_rows
                origin = (origins or {}).get(block.partition(" ")[2], "other")
                role = "gathering"
                gold = None
            band = _size_band(count)
            cell = f"{role}/{band}/{origin}"
            direct = sum(row["kind"] == "direct" for row in kept)
            details[block] = dict(cell=cell, signatures=count, scored=gold, direct=direct, cases=len(kept))
            cells[cell].update(
                blocks=1,
                signatures=count,
                **({"scored": gold} if gold is not None else {}),
                direct=direct,
                cases=len(kept),
                blocks_with_direct=int(direct > 0),
            )
    if attached.total() + exclusions.total() != pq.ParquetFile(labels / "cases.parquet").metadata.num_rows:
        raise ValueError("Unreconciled private cases")
    return {
        "gathering_only": ledger is None,
        "attached": dict(attached),
        "excluded": dict(exclusions),
        "blocks": details,
        "cells": cells,
        "missing_blocks_by_source": {k: len(v) for k, v in missing.items()},
    }


def anchor_reference(snapshot: str, block: str, ids: Sequence[str], evidence_version: str) -> str:
    """Name one direct anchor question by its frozen inputs, independent of the judge or source."""
    text = json.dumps([snapshot, block, sorted(ids), evidence_version], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def land_anchor_judgments(
    judgments: Path,
    answers: Sequence[Mapping[str, Any]],
    bylines: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    snapshot: str,
    evidence_version: str,
) -> dict[str, int]:
    """Land one round of decisive anchor answers with the original bylines that rebind them.

    Args:
        judgments: The ``labels/judgments`` folder to update.
        answers: Direct pair answers with ``block``, two original ``ids``, ``answer``, ``cohort``,
            ``size``, ``origin`` and ``role``. Uncertain answers stay in the review audit only.
        bylines: Per block, original ``signature_id``, ``paper_id``, zero-based ``author_position``,
            ``author_first`` and ``author_last`` for every landed ID.
        snapshot: Export snapshot of the drawn requests.
        evidence_version: Version of the evidence shown to the judge.

    Returns:
        Counts of landed and skipped answers.

    Raises:
        ValueError: An answer is not a pair with original bylines, or its question was already landed.
    """
    cases = pq.read_table(judgments / "cases.parquet")
    landed = set(cases.column("reference").to_pylist())
    rows: list[dict[str, Any]] = []
    blocks: set[str] = set()
    for answer in answers:
        block, ids = answer["block"], sorted(answer["ids"])
        known = {str(r["signature_id"]) for r in bylines.get(block, ())}
        if len(set(ids)) != 2 or not set(ids) <= known:
            raise ValueError(f"An anchor answer in {block!r} needs two distinct IDs with original bylines")
        if answer["answer"] not in {"same", "different"}:
            continue
        reference = anchor_reference(snapshot, block, ids, evidence_version)
        if reference in landed:
            raise ValueError(f"Anchor question already landed in {block!r}: {reference}")
        landed.add(reference)
        blocks.add(block)
        rows.append(
            {
                "block": block,
                "source": ANCHOR_STUDY,
                "kind": "direct",
                "reference": reference,
                "ids": ids,
                "answer": answer["answer"],
                "shown_count": 0,
                "target": [],
                "historical_backing": answer["cohort"],
                "historical_role": answer["role"],
                "historical_request_size": answer["size"],
                "historical_size_band": _size_band(answer["size"]),
                "surname_origin": answer["origin"],
                "gold_source_split": "development",
                "study": ANCHOR_STUDY,
            }
        )
    index = read_json_object(judgments / "source-signatures.json")
    # A shared file maps every non-November source of its block. November uses its own anchors.
    sources: dict[str, set[str]] = defaultdict(set)
    for block, source in zip(cases.column("block").to_pylist(), cases.column("source").to_pylist(), strict=True):
        if source != "november":
            sources[block].add(source)
    for block in sorted(blocks):
        key = f"anchors/{ANCHOR_STUDY}-{block.replace(' ', '_')}.arrow"
        path = local_path(judgments, key)
        previous = []
        if path.exists():
            with pa.memory_map(str(path), "r") as stream:
                previous = pa.ipc.open_file(stream).read_all().to_pylist()
        records: dict[str, dict[str, Any]] = {}
        for r in [*previous, *bylines[block]]:
            record = {
                "signature_id": str(r["signature_id"]),
                "paper_id": str(r["paper_id"]),
                "author_position": int(r["author_position"]),
                "author_block": block,
                "author_first": r["author_first"],
                "author_last": r["author_last"],
            }
            if records.setdefault(record["signature_id"], record) != record:
                raise ValueError(f"Conflicting original bylines in {block!r}")
        table = pa.Table.from_pylist(list(records.values()))
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.with_name(f".{path.name}.tmp")
        with pa.OSFile(str(staging), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)
        staging.replace(path)
        current = index.get(block)
        if isinstance(current, str):
            current = dict.fromkeys(sorted(sources[block]), current)
        index[block] = {**(current or {}), ANCHOR_STUDY: key}
    replace_json(judgments / "source-signatures.json", index, private=True)
    staging = judgments / ".cases.parquet.tmp"
    pq.write_table(
        pa.concat_tables([cases, pa.Table.from_pylist(rows, schema=cases.schema)]), staging, compression="zstd"
    )
    staging.replace(judgments / "cases.parquet")
    return {"landed": len(rows), "abstained": len(answers) - len(rows)}


def coverage_markdown(coverage: Mapping[str, Any]) -> str:
    """Summarize actual request coverage. Count a cell as covered when it has at least one direct pair."""
    by_role: dict[str, Counter[str]] = defaultdict(Counter)
    by_size: dict[str, Counter[str]] = {band: Counter() for band in _BANDS}
    for key, counts in coverage["cells"].items():
        role, band, _origin = key.split("/", 2)
        for totals in (by_role[role], by_size[band]):
            totals.update(counts)
            totals.update(cells=1, covered=int(counts["direct"] > 0))
    gathering = coverage.get("gathering_only", False)
    scope = (
        "Author matches only. No Gold or role eligibility check was applied. "
        if gathering
        else "Each row counts eligible Gold mentions and reattached historical direct pairs. The validation reserve "
        "is separate from the remaining fit pool. "
    )
    lines = [
        "# Private gathering coverage" if gathering else "# Private development coverage",
        "",
        scope + "A covered size and surname-origin cell can have as little as one pair. "
        "Counts describe available evidence and do not establish representativeness.",
    ]
    for label, summary in (("Role", by_role), ("Request size", by_size)):
        lines.extend(
            [
                "",
                f"| {label} | Blocks | Gold mentions | Direct pairs | Blocks with pairs | Cells covered / observed |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for group, row in summary.items():
            gold_count = "—" if gathering else f"{row['scored']:,}"
            lines.append(
                f"| {group} | {row['blocks']:,} | {gold_count} | {row['direct']:,} | "
                f"{row['blocks_with_direct']:,} | {row['covered']} / {row['cells']} |"
            )
    lines.extend(["", "## Historical cases", ""])
    for title, values in (
        ("Attached by original source and scope", coverage["attached"]),
        ("Excluded by reason", coverage["excluded"]),
        ("Distinct missing block names per source", coverage["missing_blocks_by_source"]),
    ):
        if values:
            lines.extend([title, "", *[f"- {k} — {v:,}" for k, v in sorted(values.items())], ""])
    lines.append("Keep group judgments intact. Rebuild link candidates on the new profiles before reviewing a link.")
    return "\n".join(lines) + "\n"
