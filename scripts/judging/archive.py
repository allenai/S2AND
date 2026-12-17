"""Look up the historical evaluation bank and Pilot-100 once on the frozen development comparison."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from s2and._atomic_io import write_fresh_json
from s2and._sha256 import sha256_file
from scripts.common.arrow_roots import read_json_object
from scripts.common.block_roles import load_block_roles, normalize_block_key, size_band
from scripts.common.identity_ledger import IdentityLedger, load_identity_ledger
from scripts.eps.changes import Assignments
from scripts.eps.compare_assignments import read_pair
from scripts.intake.attach_manual_labels import _arrow_rows, resolve_anchors

_DEV = re.compile("eval26-unlabeled|val-and-eval-deep")
_TRAIN = re.compile("fit-train-non-orcid|fit-train-specter-nn|p11c-clean-gt15-train")
_CONTROL = re.compile("ctrl|control")


@dataclass(frozen=True)
class Example:
    """One unopposed direct question before reattachment."""

    block: str
    a: str
    b: str
    verdict: str
    method: str


@dataclass
class _Votes:
    block: str
    rejected: bool = False
    evaluation: bool = False
    verdicts: set[str] = field(default_factory=set)
    decisive: set[str] = field(default_factory=set)


def bank_examples(version: Path, panels: Path) -> tuple[list[Example], dict[str, int]]:
    """Reconcile original controls, retries and reverse questions before filtering direct pairs."""
    original = {}
    for path in sorted(panels.glob("panel*/private/item_meta.json")):
        for key, item in read_json_object(path).items():
            if key in original or key != f"{item['shard']}::{item['item']}":
                raise ValueError(f"Ambiguous original panel index in {path}")
            original[key] = (item["stratum"], item["gold"] is not None)
    if not original:
        raise ValueError("Require original private panel indexes to identify unmarked controls")
    evaluations, questions, controls, sol, retries = set(), set(), set(), set(), set()
    pairs: dict[tuple[str, str], _Votes] = {}
    parquet = pq.ParquetFile(version / "judgments.parquet")
    meta = read_json_object(version / "manifest.json")
    columns = [
        "block",
        "pair_id",
        "package",
        "item",
        "stratum",
        "judge",
        "control",
        "verdict",
        "query_signature_id",
        "shown_group_signature_ids",
        "target_signature_ids",
    ]
    for batch in parquet.iter_batches(columns=columns, batch_size=8192, use_threads=False):
        for row in batch.to_pylist():
            block = normalize_block_key(row["block"])
            package, stratum, judge = row["package"], row["stratum"], row["judge"]
            question = row["pair_id"]
            questions.add(question)
            if package.startswith("2026-12-05-eval26-unlabeled-"):
                evaluations.add(block)
            planted = bool(_CONTROL.search(stratum))
            if judge == "sol":
                key = f"{package}::{row['item']}"
                if original.pop(key, None) != (stratum, planted):
                    raise ValueError(f"Missing or inconsistent source control provenance for {key}")
                sol.add(question)
            elif judge == "sol_web":
                retries.add(question)
            if row["control"] or planted:
                controls.add(question)
            shown = row["shown_group_signature_ids"]
            if len(shown) != 1:
                continue
            a, b = sorted((row["query_signature_id"], shown[0]))
            if (a, b) not in pairs:
                pairs[a, b] = _Votes(block)
            votes = pairs[a, b]
            votes.rejected |= (
                a == b
                or votes.block != block
                or question in controls
                or row["target_signature_ids"] != shown
                or bool(_TRAIN.search(package))
            )
            votes.evaluation |= bool(_DEV.search(package)) or (
                "hard-eval26-giant-linker" in package and stratum.startswith("eval_")
            )
            if row["verdict"] in {"same", "different"}:
                votes.verdicts.add(row["verdict"])
                votes.decisive.add(judge)
    if original or retries - sol or meta["judgments"] != parquet.metadata.num_rows or meta["pairs"] != len(questions):
        raise ValueError("Unreconciled source items, retries or bank counts")
    records = [
        Example(v.block, a, b, next(iter(v.verdicts)), "sol_astra" if {"sol", "astra"} <= v.decisive else "other")
        for (a, b), v in pairs.items()
        if not v.rejected and v.evaluation and v.block in evaluations and len(v.verdicts) == 1
    ]
    return records, {
        "questions": len(questions),
        "controls": len(controls),
        "evaluation_blocks": len(evaluations),
        "direct": len(records),
        "sol_astra": sum(r.method == "sol_astra" for r in records),
    }


def pilot_examples(path: Path) -> list[Example]:
    """Read the combined natural Pilot-100 file once, including Pilot-50."""
    rows = pq.read_table(
        path, columns=["block", "sid_a", "sid_b", "n_orcid_endpoints", "final_verdict", "label_source"]
    ).to_pylist()
    seen = set()
    examples = []
    for row in rows:
        a, b = sorted((row["sid_a"], row["sid_b"]))
        # The merged Pilot-100 file left this field null on the original Pilot-50.
        legacy = row["label_source"] == "pilot50_cascade" and row["n_orcid_endpoints"] is None
        if a == b or (a, b) in seen or (not legacy and row["n_orcid_endpoints"] not in (0, 1)):
            raise ValueError("Expected distinct, natural Pilot-100 pairs")
        seen.add((a, b))
        if row["final_verdict"] in ("same", "different"):
            examples.append(Example(normalize_block_key(row["block"]), a, b, row["final_verdict"], row["label_source"]))
    return examples


def _attach(block: str, path: Path, ids: set[str], ledger: IdentityLedger) -> dict[str, str]:
    """Bind old signature IDs to unique paper positions and compatible names in the same block."""
    rows = _arrow_rows(
        path,
        ["signature_id", "paper_id", "author_position", "author_block", "author_first", "author_last"],
        "signature_id",
        ids,
    )
    anchors = []
    slots = {}
    for row in rows:
        sid = row["signature_id"]
        if normalize_block_key(row["author_block"]) != block or sid in slots:
            raise ValueError("Wrong block or duplicate historical signature")
        slots[sid] = (str(row["paper_id"]), row["author_position"])
        anchors.append(
            {
                "corpus_paper_id": row["paper_id"],
                "position": row["author_position"],
                "first": row["author_first"],
                "last": row["author_last"],
                "anchor_status": "anchored",
            }
        )
    if slots.keys() != ids:
        raise ValueError(f"Historical signatures missing for {block}")
    matches = resolve_anchors(anchors, ledger.evidence, [block])
    return {sid: current for sid, slot in slots.items() if (current := matches[slot][1]) is not None}


def study_sources(index: Mapping[str, Any], root: Path, study: str) -> dict[str, Path]:
    """Resolve each block's original signature file for one study.

    The label store keys a block's files by study once it holds more than one. Older maps name one file per block.
    """
    return {
        normalize_block_key(block): root / path
        for block, entry in index.items()
        if (path := entry.get(study) if isinstance(entry, dict) else entry)
    }


def lookup(
    examples: Sequence[Example],
    ledger: IdentityLedger,
    sources: Mapping[str, Path],
    candidate: Assignments,
    incumbent: Assignments,
) -> dict[str, Any]:
    """Freeze eligible pairs first. Changes are alerts, never estimated population error rates."""
    blocks = set(ledger.role_blocks("dev_test"))
    if blocks != candidate.keys() or blocks != incumbent.keys():
        raise ValueError("Historical lookup requires the exact dev_test comparison")
    available: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        available[example.block].append(example)
    kept = {}
    exclusions: Counter[str] = Counter()
    hashes = {}
    for block, rows in available.items():
        if block not in blocks:
            exclusions["outside_dev"] += len(rows)
            continue
        if block not in sources:
            raise ValueError(f"Supply the historical Arrow signatures for {block}")
        hashes[block] = sha256_file(sources[block])
        ids = {s for row in rows for s in (row.a, row.b)}
        mapped = _attach(block, sources[block], ids, ledger)
        view = ledger.for_block(block)
        view.require_signatures(candidate[block])
        view.require_signatures(incumbent[block])
        gold = view.scored()
        by_pair: dict[tuple[str, str], list[Example]] = defaultdict(list)
        for row in rows:
            if row.a not in mapped or row.b not in mapped:
                exclusions["unattached"] += 1
                continue
            a, b = sorted((mapped[row.a], mapped[row.b]))
            if a == b or not all(view.eligibility(s).fit_ok for s in (a, b)):
                exclusions["ineligible_or_collapsed"] += 1
                continue
            by_pair[a, b].append(row)
        for (a, b), group in by_pair.items():
            if len({r.verdict for r in group}) != 1:
                exclusions["conflict"] += len(group)
                continue
            exclusions["duplicate"] += len(group) - 1
            methods = sorted({r.method for r in group})
            kept[block, a, b] = (group[0].verdict, methods, int(a in gold) + int(b in gold))
    changes = []
    strata: dict[str, Counter[str]] = defaultdict(Counter)
    for (block, a, b), (verdict, methods, coverage) in kept.items():
        before = incumbent[block][a] == incumbent[block][b]
        after = candidate[block][a] == candidate[block][b]
        key = f"{size_band(len(candidate[block]))}/{coverage} gold/{','.join(methods)}"
        strata[key]["retained"] += 1
        if before == after:
            continue
        # The error type is defined by the label. A correct new join fixes an old split.
        outcome = ("fixed" if after == (verdict == "same") else "introduced") + (
            "_split" if verdict == "same" else "_join"
        )
        strata[key][outcome] += 1
        changes.append(
            {
                "block": block,
                "a": a,
                "b": b,
                "verdict": verdict,
                "outcome": outcome,
                "stratum": key,
                "profile": (candidate if after else incumbent)[block][a],
            }
        )
    return {
        "available": len(examples),
        "available_blocks": len(available),
        "retained": len(kept),
        "retained_blocks": len({key[0] for key in kept}),
        "measured": bool(kept),
        "changed": len(changes),
        "changed_blocks": len({row["block"] for row in changes}),
        "exclusions": dict(exclusions),
        "by_stratum": dict(strata),
        "alerts": changes,
        "source_sha256": hashes,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "identity-evidence",
        "block-role-assignments",
        "candidate",
        "incumbent",
        "draw",
        "bank-version",
        "panels",
        "pilot",
        "source-signatures",
        "output-json",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    ledger = load_identity_ledger(args.identity_evidence, load_block_roles(args.block_role_assignments))
    draw = read_json_object(args.draw)
    if (
        draw["study"] != "clustering"
        or draw["role"] != "dev_test"
        or any(draw[k] != v for k, v in ledger.bindings.items())
    ):
        raise ValueError("Freeze the blind draw for this development population before archive lookup")
    candidate, incumbent, provenance = read_pair(ledger, "dev_test", args.candidate, args.incumbent)
    if draw["arms"] != provenance["arms"]:
        raise ValueError("Freeze the blind sample for these exact production replays")
    index = read_json_object(args.source_signatures)
    bank, counts = bank_examples(args.bank_version, args.panels)
    pilot = pilot_examples(args.pilot)
    if {e.block for e in pilot} & {e.block for e in bank}:
        raise ValueError("Unexpected block overlap between Pilot-100 and the historical evaluation panel")
    report: dict[str, Any] = {
        **ledger.bindings,
        "role": "dev_test",
        "draw_sha256": sha256_file(args.draw),
        "bank_sha256": sha256_file(args.bank_version / "judgments.parquet"),
        "pilot_sha256": sha256_file(args.pilot),
        "bank_manifest_sha256": sha256_file(args.bank_version / "manifest.json"),
        "panel_index_sha256": {
            path.relative_to(args.panels).as_posix(): sha256_file(path)
            for path in sorted(args.panels.glob("panel*/private/item_meta.json"))
        },
        "inventory": counts,
    }
    for name, study, rows in (("bank", "v483", bank), ("pilot100", "pilot100", pilot)):
        sources = study_sources(index, args.source_signatures.parent, study)
        report[name] = lookup(rows, ledger, sources, candidate, incumbent)
    write_fresh_json(args.output_json, report, private=True)
    print(json.dumps({k: report[k]["retained"] for k in ("bank", "pilot100")}))


if __name__ == "__main__":
    main()
