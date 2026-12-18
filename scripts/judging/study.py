"""Publish an already sampled blind study, freeze two independent verdict sets, then score."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from random import Random
from typing import Any

from s2and._atomic_io import write_fresh_json
from s2and._sha256 import sha256_file
from scripts.common.arrow_roots import read_json_object
from scripts.common.block_roles import load_block_roles, normalize_block_key
from scripts.common.identity_ledger import IdentityLedger, load_identity_ledger
from scripts.eps.changes import EVENT_REVIEWS
from scripts.judging.controls import plant_controls, read_controls
from scripts.judging.review_packets import Question, clean_separators, publish_package
from scripts.judging.scoring import cutoff_report, paired_report

Row = dict[str, Any]


def _draw(path: Path) -> Row:
    draw = read_json_object(path)
    expected = {
        "clustering": {"dev_test"},
        "upgrade": {"dev_test"},
        "linker": {"dev_test", "final_test"},
        "cutoff": {"gate_thresh"},
    }
    if draw.get("status", "draw") != "draw" or draw["role"] not in expected[draw["study"]]:
        raise ValueError("Expected a frozen, eligible draw for this study and role")
    return draw


def _items(index: int, row: Row) -> list[Question]:
    """A switch presents two independent questions for one scored decision."""
    return [
        Question(
            row["block"],
            row["query_signature_id"],
            tuple(members),
            tuple(row.get("shown", row["targets"])[arm]),
            row["stratum"],
            decision=index,
            arm=arm,
        )
        for arm, members in row["targets"].items()
    ]


def _control_counts(natural: int) -> tuple[int, int, int]:
    total = max(2, math.ceil(natural / 8))
    if not 0.10 <= total / (natural + total) <= 0.15:
        raise ValueError("Too few new items for both control classes at the 10–15% rate")
    same = total // 2
    hard = max(1, (total - same) // 2)
    return same, total - same - hard, hard


def package(args: argparse.Namespace, ledger: IdentityLedger) -> Row:
    """Keep sampled questions intact and use only verified control candidates from the same role."""
    draw = _draw(args.draw)
    if any(draw.get(k) != v for k, v in ledger.bindings.items()):
        raise ValueError("Draw and packet must use the same frozen ledger")
    blocks = set(ledger.role_blocks(draw["role"]))
    protocol = read_json_object(args.protocol)
    families = protocol["families"]
    if (
        not isinstance(families, list)
        or len(families) != 2
        or len({name.strip().casefold() for name in families}) != 2
        or not all(name.strip() for name in families)
        or not protocol["study_id"].strip()
        or type(protocol["max_items"]) is not int
        or protocol["max_items"] < 1
    ):
        raise ValueError("Predeclare a study ID, two independent judge families and an item budget")
    if args.orcid_cache.resolve().is_relative_to(args.output_dir.resolve()):
        raise ValueError("The ORCID cache must be private")
    required: dict[str, set[str]] = defaultdict(set)
    chosen = []
    used = set()
    for index, row in enumerate(draw["decisions"]):
        for item in _items(index, row):
            if item.block not in blocks:
                raise ValueError("Review evidence outside the frozen role")
            required[item.block].update((item.query_signature_id, *item.target_signature_ids))
            if item.identity in used:
                raise ValueError("Duplicate blind question")
            used.add(item.identity)
            chosen.append(item)
    fresh = len(chosen)
    # Check complete targets without keeping every giant's ledger.
    for block in sorted(required):
        view = ledger.for_block(block)
        if any(not view.eligibility(sid).fit_ok for sid in required[block]):
            raise ValueError("Ineligible drawn evidence. Rebuild the frame before judging")
    rng = Random(draw["seed"])
    controls = []
    if fresh:
        same, different, hard = _control_counts(fresh)
        if fresh + same + different + hard > protocol["max_items"]:
            raise ValueError("The predeclared study budget is exhausted")
        # Controls easier than the new items would overstate judge accuracy. Offer the sample's
        # display sizes, and match its query affiliation presence too.
        sizes = [len(item.shown_group_signature_ids) for item in chosen]
        pool = read_controls(args.controls, blocks, used, rng, sizes)
        quotas = {"same": same, "different": different, "different_same_name": hard}
        controls = plant_controls(pool, quotas, ledger, args.orcid_cache, rng, natural=chosen)
        chosen.extend(controls)
    rng.shuffle(chosen)
    count = {"decisions": len(draw["decisions"]), "new_items": fresh, "controls": len(controls)}
    study = {
        **count,
        "draw_sha256": sha256_file(args.draw),
        "protocol_sha256": sha256_file(args.protocol),
        "families": families,
        "control_pool_sha256": sha256_file(args.controls) if fresh else None,
    }
    publish_package(
        chosen,
        package=protocol["study_id"],
        output_dir=args.output_dir,
        key_path=args.key,
        ledger=ledger,
        study=study,
        frozen_ids=None,
    )
    return count


def read_verdicts(payload: bytes, expected: set[int], source: Path, *, blocks: Mapping[int, str]) -> dict[int, str]:
    """Require one valid verdict and confidence for every numbered item."""
    votes: dict[int, str] = {}
    names = {i: normalize_block_key(block).partition(" ")[2] for i, block in blocks.items()}
    surnames = {name for name in names.values() if name}
    patterns = {name: re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)") for name in surnames}
    for line_number, raw in enumerate(io.BytesIO(payload), 1):
        line = clean_separators(raw.decode("utf-8-sig"))
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}:{line_number}: malformed JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{source}:{line_number}: expected an object")
        item, verdict, confidence = row.get("item"), row.get("verdict"), row.get("confidence")
        if type(item) is not int or item not in expected or item in votes:
            raise ValueError(f"{source}:{line_number}: unknown or repeated item {item!r}")
        if verdict not in ("same", "different", "cannot_tell") or confidence not in ("low", "medium", "high"):
            raise ValueError(f"{source}:{line_number}: invalid verdict or confidence")
        reason = row.get("reason") or ""
        if not isinstance(reason, str):
            raise ValueError(f"{source}:{line_number}: invalid reason")
        if reason and (target := names.get(item)):
            stripped = "".join(
                ch for ch in unicodedata.normalize("NFKD", clean_separators(reason)) if not unicodedata.combining(ch)
            )
            text = re.sub(r"(?:https?://|www\.)\S+", "", stripped.casefold())
            # A compound surname is one block word. Join up to four adjacent words, never parts of a word.
            words = re.findall(r"\w+", text)
            joined = {"".join(words[i:j]) for i in range(len(words)) for j in range(i + 1, min(i + 4, len(words)) + 1)}
            if (
                not patterns[target].search(text)
                and target not in joined
                and any(
                    pattern.search(text)
                    for surname, pattern in patterns.items()
                    if surname != target and surname not in target
                )
            ):
                raise ValueError(f"Possible item rotation at {source}:{line_number}. Rejudge the entire packet")
        votes[item] = verdict
    if missing := expected - votes.keys():
        raise ValueError(f"{source}: missing {len(missing)} items, starting with {sorted(missing)[:5]}")
    return votes


def _vote_files(paths: Sequence[Sequence[str]], families: list[str]) -> dict[str, Path]:
    result = {family: Path(path) for family, path in paths}
    if (
        len(result) != len(paths)
        or not result.keys() <= set(families)
        or len({p.resolve() for p in result.values()}) != len(result)
    ):
        raise ValueError("Use one independent verdict file per declared family")
    return result


def _freeze(args: argparse.Namespace, key: Row) -> tuple[dict[int, Row], list[dict[int, str]], Row]:
    """Archive the exact input bytes and retry precisely the undecided single-judge items once."""
    records = {int(i): row for i, row in key["items"].items()}
    blocks = {i: r["block"] for i, r in records.items()}
    families = key["study"]["families"]
    originals = _vote_files(args.judge, families)
    retry = _vote_files(args.medium, families)
    if set(originals) != (set(families) if records else set()):
        raise ValueError("Require both declared families whenever a new question is sent")
    archive = {}
    votes: list[dict[int, str]] = []
    for name in families:
        result: dict[int, str] = {}
        for effort, paths, expected in (("initial", originals, set(records)), ("medium", retry, None)):
            if expected is None:
                expected = {i for i, v in result.items() if v == "cannot_tell"}
            if bool(expected) != (name in paths):
                raise ValueError(f"Require exactly one medium retry for every cannot_tell by {name}")
            if not expected:
                continue
            path = paths[name]
            payload = path.read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            answers = read_verdicts(payload, expected, path, blocks=blocks)
            archive.setdefault(name, {})[effort] = {"sha256": digest, "count": len(answers)}
            frozen = args.output_dir / f"{digest}.jsonl"
            if not frozen.exists():
                frozen.write_bytes(payload)
            result.update(answers)
        votes.append(result)
    return records, votes, archive


def _outcome(first: str, second: str, any_committed: bool) -> str:
    """Paired studies need agreement. A cutoff label needs one committed judge and no opposing one."""
    committed = {first, second} - {"cannot_tell"}
    if len(committed) == 2:
        return "conflict" if any_committed else "undecided"
    if committed and (any_committed or first == second):
        return committed.pop()
    return "undecided"


def _check_controls(records: Mapping[int, Row], votes: list[dict[int, str]], any_committed: bool) -> Row:
    by_gold = {label: [i for i, r in records.items() if r["gold_verdict"] == label] for label in ("same", "different")}
    same, different = by_gold["same"], by_gold["different"]
    if (
        not same
        or not different
        or not any(records[i]["stratum"] == "control_different_same_name" for i in different)
        or not 0.10 <= (len(same) + len(different)) / len(records) <= 0.15
    ):
        raise ValueError("Insufficient planted controls or missing hard negatives")
    individual = [sum(v[i] == "different" for i in different) for v in votes]
    agree_diff = sum(all(v[i] == "different" for v in votes) for i in different)
    agree_same = sum(all(v[i] == "same" for v in votes) for i in same)
    # A lone committed answer becomes a cutoff label, so each judge's own wrong answers count there.
    wrong = [
        {"same": sum(v[i] == "different" for i in same), "different": sum(v[i] == "same" for i in different)}
        for v in votes
    ]
    return {
        "same": len(same),
        "different": len(different),
        "different_correct": individual,
        "committed_wrong": wrong,
        "consensus_same": agree_same,
        "consensus_different": agree_diff,
        "passed": min(individual) * 100 >= 80 * len(different)
        and agree_diff * 100 >= 70 * len(different)
        and agree_same * 100 >= 85 * len(same)
        and (
            not any_committed
            or all(w["same"] * 10 <= len(same) and w["different"] * 10 <= len(different) for w in wrong)
        ),
    }


def score(args: argparse.Namespace) -> Row:
    """Freeze both families first. A failed control check produces no unblinded estimate."""
    draw = _draw(args.draw)
    key = read_json_object(args.key)
    study = key["study"]
    if sha256_file(args.draw) != study["draw_sha256"] or sha256_file(args.packet) != key["package_sha256"]:
        raise ValueError("Use the draw and packet bound to this study key")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    records, votes, archive = _freeze(args, key)
    provenance = {
        "key_sha256": sha256_file(args.key),
        "draw_sha256": study["draw_sha256"],
        "votes": archive,
        "study": draw["study"],
        "role": draw["role"],
        "ledger": key["ledger"],
        "protocol_sha256": study["protocol_sha256"],
    }
    write_fresh_json(args.output_dir / "frozen.json", provenance, private=True)
    first, second = votes
    any_committed = draw["study"] == "cutoff"
    # An event review also takes a lone committed answer, so each judge's own control errors count for it.
    lone = any_committed or any(name in draw for name in EVENT_REVIEWS.values())
    if records:
        checks = _check_controls(records, votes, lone)
        provenance["controls"] = checks
        if not checks["passed"]:
            return {**provenance, "status": "hold", "reason": "failed_controls"}
    rows: list[Row] = [{**row, "votes": {}, "committed": {}} for row in draw["decisions"]]
    for number, record in records.items():
        if record["gold_verdict"] is None:
            row, answers = rows[record["decision"]], (first[number], second[number])
            row["votes"][record["arm"]] = _outcome(*answers, any_committed)
            row["committed"][record["arm"]] = _outcome(*answers, True)
    if any(row["votes"].keys() != row["targets"].keys() for row in rows):
        raise ValueError("Missing paired answers")
    if draw["study"] == "cutoff":
        provenance.update(model_manifest_sha256=draw["model_manifest_sha256"], eps=draw["eps"])
        return {**provenance, **cutoff_report(draw, rows)}
    return {**provenance, **paired_report(draw, rows)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("package")
    evaluate = sub.add_parser("score")
    for cmd in (build, evaluate):
        for name in ("draw", "key", "output-dir"):
            cmd.add_argument("--" + name, type=Path, required=True)
    for name in ("identity-evidence", "block-role-assignments", "protocol", "controls", "orcid-cache"):
        build.add_argument("--" + name, type=Path, required=True)
    evaluate.add_argument("--packet", type=Path, required=True)
    for name in ("judge", "medium"):
        evaluate.add_argument("--" + name, action="append", nargs=2, metavar=("FAMILY", "JSONL"), default=[])
    args = parser.parse_args(argv)
    if args.command == "package":
        ledger = load_identity_ledger(args.identity_evidence, load_block_roles(args.block_role_assignments))
        print(json.dumps(package(args, ledger)))
    else:
        report = score(args)
        write_fresh_json(args.output_dir / "result.json", report, private=True)
        print(json.dumps({k: v for k, v in report.items() if k in ("status", "cutoffs", "controls")}))
        if report["status"] in {"hold", "stop"}:
            raise SystemExit("Review required. See the frozen study result")


if __name__ == "__main__":
    main()
