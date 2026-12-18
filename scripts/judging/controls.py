"""Select verified same-person, different-person and namesake controls for a blind release study.

Run as a module to build the unlabeled candidate pool and the given names for one frozen role.
"""

from __future__ import annotations

import argparse
import json
import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from random import Random
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from s2and.text import normalize_orcid
from scripts.common.arrow_roots import read_json_object, resolved_manifest_artifact_path
from scripts.common.block_roles import load_block_roles, normalize_block_key
from scripts.common.identity_ledger import IdentityLedger, load_identity_ledger
from scripts.judging.review_packets import Question

# Question difficulty: shown target papers, and whether the query shows an affiliation.
Cell = tuple[int, bool]


def _required_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _signature_ids(value: Any, field: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field} must be a list of signature IDs")
    ids = tuple(_required_text(sid, field) for sid in value)
    if len(set(ids)) != len(ids):
        raise ValueError(f"{field} contains duplicate signature IDs")
    return ids


def read_controls(
    path: Path, blocks: set[str], used: set[tuple[str, ...]], rng: Random, shown_sizes: Collection[int]
) -> list[Question]:
    """Validate external candidates and exclude any question already shown in the study.

    A row without its own display offers one display per size the sample shows, capped by its
    target, so `plant_controls` can match the sample's mix of display sizes.
    """
    sizes = sorted(set(shown_sizes))
    if not sizes or sizes[0] < 1:
        raise ValueError("Give the number of target papers each sampled question shows")
    pool = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, use_threads=False):
        for row in batch.to_pylist():
            block = normalize_block_key(_required_text(row["block"], "block"))
            if block not in blocks:
                raise ValueError("Control evidence outside the frozen role")
            if (
                row.get("control")
                or row.get("disputed_control")
                or any(row.get(k) is not None for k in ("gold_verdict", "inclusion_probability"))
            ):
                raise ValueError("Provide an unlabeled control pool without sampling weights")
            query = _required_text(row["query_signature_id"], "query_signature_id")
            target = _signature_ids(row["target_signature_ids"], "target_signature_ids")
            component = row.get("target_component")
            if component is not None:
                component = _required_text(component, "target_component")
            shown = row.get("shown_group_signature_ids")
            if shown is None:
                displays = [rng.sample(sorted(target), n) for n in sorted({min(len(target), n) for n in sizes})]
            else:
                displays = [shown]
            for display in displays:
                group = _signature_ids(display, "shown_group_signature_ids")
                if not group or query in target or not set(group) <= set(target):
                    raise ValueError(f"Invalid control target for {query!r}")
                item = Question(block, query, target, group, "control_pool", target_component=component)
                if item.identity not in used:
                    used.add(item.identity)
                    pool.append(item)
    return pool


def _has_affiliation(value: object) -> bool:
    # The packet drops blank affiliations, so only text counts.
    if isinstance(value, str):
        return bool(value.strip())
    return isinstance(value, (list, tuple)) and any(isinstance(text, str) and text.strip() for text in value)


def _signature_rows(directory: Path, ids: Collection[str], columns: list[str]) -> list[dict[str, Any]]:
    manifest = directory / "manifest.json"
    path = resolved_manifest_artifact_path(
        manifest, read_json_object(manifest)["paths"]["signatures"], key="signatures"
    )
    # A plain read releases the file on return. A memory map keeps it locked on Windows.
    with pa.OSFile(str(path), "rb") as source:
        table = pa.ipc.open_file(source).read_all()
    table = table.select([column for column in columns if column in table.column_names])
    return table.filter(pc.field("signature_id").isin(pa.array(sorted(ids), type=pa.string()))).to_pylist()


def _query_affiliations(ledger: IdentityLedger, items: Collection[Question]) -> dict[tuple[str, str], bool]:
    """Read from the frozen signatures whether each query shows an affiliation."""
    queries: dict[str, set[str]] = defaultdict(set)
    for item in items:
        queries[item.block].add(item.query_signature_id)
    found = {}
    for block, directory in ledger.evidence.dataset_dirs(queries.keys()).items():
        for row in _signature_rows(directory, queries[block], ["signature_id", "author_affiliations"]):
            found[block, row["signature_id"]] = _has_affiliation(row.get("author_affiliations"))
    if sum(map(len, queries.values())) != len(found):
        raise ValueError("Query signatures are missing from the frozen Arrow dataset")
    return found


def _matched_order(
    pool: Sequence[Question],
    same_person: Mapping[Question, bool],
    cells: Mapping[Question, Cell],
    natural: Collection[Cell],
) -> list[Question]:
    """Order verified candidates so the controls of each answer follow the sample's difficulty mix.

    Within same-person and within different-person candidates, a candidate's key is its rank in
    its cell plus one half, over the sample's count for that cell. Any prefix then splits the
    cells in proportion to the sample. Cells the sample lacks follow as the fallback, and ties
    keep pool order. Publishing requires a control showing at least three papers, and one
    without a query affiliation, whenever the sample has such a question. Candidates that
    supply these go first, same-person ones before others.

    Args:
        pool: Candidates in their shuffled order.
        same_person: Whether each verified candidate's query and target are one identity.
        cells: Shown paper count and query affiliation presence of each verified candidate.
        natural: The cell of every sampled question.

    Returns:
        The verified candidates in order of preference.
    """
    counts = Counter(natural)
    ranks: Counter[tuple[bool, Cell]] = Counter()
    keys: dict[Question, tuple[float, int]] = {}
    for index, item in enumerate(pool):
        if item not in same_person:
            continue
        group = same_person[item], cells[item]
        keys[item] = ((ranks[group] + 0.5) / counts[cells[item]] if counts[cells[item]] else math.inf, index)
        ranks[group] += 1
    ordered = sorted(keys, key=keys.__getitem__)
    rules: list[Callable[[Cell], bool]] = [lambda cell: cell[0] >= 3, lambda cell: not cell[1]]
    unmet = [rule for rule in rules if any(map(rule, counts))]
    first: list[Question] = []
    for group in (True, False):
        members = [item for item in ordered if same_person[item] is group]
        while unmet:
            best = max(members, key=lambda item: sum(rule(cells[item]) for rule in unmet), default=None)
            if best is None or not any(rule(cells[best]) for rule in unmet):
                break
            first.append(best)
            members.remove(best)
            unmet = [rule for rule in unmet if not rule(cells[best])]
    return first + [item for item in ordered if item not in first]


def _given_names(orcid: str, cache: Path) -> str:
    if normalize_orcid(orcid) != orcid:
        raise ValueError(f"Invalid ledger ORCID {orcid!r}")
    path = cache / f"{orcid}.json"
    if not path.is_file():
        raise ValueError(f"Missing frozen ORCID person record for control verification: {path}")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data["status"] != 200:
        return ""
    person = data["person"]
    if not isinstance(person, Mapping):
        raise ValueError(f"Invalid ORCID person record for {orcid}")
    person_path = person.get("path")
    if person_path is not None and person_path != f"/{orcid}/person":
        raise ValueError(f"ORCID person record does not match the requested ID {orcid}")
    names = (person.get("name") or {}).get("given-names") or {}
    return _normalized(names.get("value"))


def _normalized(name: str | None) -> str:
    return " ".join(unicodedata.normalize("NFKC", name or "").casefold().split())


def _control_identities(pool: list[Question], ledger: IdentityLedger) -> dict[Question, tuple[str, str]]:
    # Check the whole component for conflicts, and require Gold on every displayed paper.
    # Keep only the two identities per verified question, never all blocks' evidence rows.
    by_block: dict[str, list[Question]] = defaultdict(list)
    for item in pool:
        by_block[item.block].append(item)
    verified = {}
    for block, items in by_block.items():
        view = ledger.for_block(block)
        for item in items:
            query = view.eligibility(item.query_signature_id).score_orcid
            if not query or not all(view.eligibility(sid).score_orcid for sid in item.shown_group_signature_ids):
                continue
            target = view.component_label(item.target_signature_ids)
            if target is not None:
                verified[item] = (query, target)
    return verified


def plant_controls(
    pool: list[Question],
    quotas: dict[str, int],
    ledger: IdentityLedger,
    cache: Path,
    rng: Random,
    natural: Sequence[Question] = (),
) -> list[Question]:
    """Reserve ambiguous negatives for whichever quota still needs them.

    With sampled questions given, prefer controls whose shown paper count and query affiliation
    presence follow the sample within each answer, and fall back to any verified control. Use
    one display of each candidate question at most.
    """
    verified = _control_identities(pool, ledger)
    rng.shuffle(pool)
    if natural:
        affiliated = _query_affiliations(ledger, [*natural, *verified])

        def cell(item: Question) -> Cell:
            return len(item.shown_group_signature_ids), affiliated[item.block, item.query_signature_id]

        same_person = {item: query == target for item, (query, target) in verified.items()}
        pool = _matched_order(pool, same_person, {item: cell(item) for item in verified}, list(map(cell, natural)))
    names: dict[str, str] = {}
    same: list[Question] = []
    different: list[Question] = []
    same_name: list[Question] = []
    either: list[Question] = []
    order: dict[tuple[str, ...], int] = {}
    taken: set[tuple[str, str, frozenset[str]]] = set()
    for index, item in enumerate(pool):
        different_needed = max(0, quotas["different"] - len(different))
        same_name_needed = max(0, quotas["different_same_name"] - len(same_name))
        if len(same) == quotas["same"] and different_needed + same_name_needed <= len(either):
            break
        question = (item.block, item.query_signature_id, frozenset(item.target_signature_ids))
        if item not in verified or question in taken:
            continue
        query_identity, target_identity = verified[item]
        order[item.identity] = index
        bucket = None
        if query_identity == target_identity:
            if len(same) < quotas["same"]:
                bucket = same
        elif different_needed + same_name_needed > len(either):
            for orcid in (query_identity, target_identity):
                if orcid not in names:
                    names[orcid] = _given_names(orcid, cache)
            first, second = names[query_identity], names[target_identity]
            if not first or not second:
                continue
            matches_initial = first[0] == second[0] and quotas["different_same_name"] > 0
            if matches_initial and first != second and quotas["different"]:
                bucket = either
            elif matches_initial and same_name_needed:
                bucket = same_name
            elif first != second and different_needed:
                bucket = different
        if bucket is not None:
            bucket.append(item)
            taken.add(question)

    same_name_needed = quotas["different_same_name"] - len(same_name)
    same_name.extend(either[:same_name_needed])
    different.extend(either[same_name_needed : same_name_needed + quotas["different"] - len(different)])
    candidates: dict[str, list[Question]] = {
        "same": same,
        "different": different,
        "different_same_name": same_name,
    }
    if shortfall := {
        kind: quotas[kind] - len(items) for kind, items in candidates.items() if len(items) < quotas[kind]
    }:
        raise ValueError(f"Insufficient ledger-pure control candidates, shortfall {shortfall}")
    selected = [
        replace(item, gold_verdict="same" if kind == "same" else "different", stratum=f"control_{kind}")
        for kind, items in candidates.items()
        for item in items
    ]
    return sorted(selected, key=lambda item: order[item.identity])


def build(
    ledger: IdentityLedger, role: str, output_dir: Path, *, per_block: int = 60, seed: int = 42
) -> dict[str, int]:
    """Write unlabeled Gold candidates from one role and each identity's usual byline given name.

    The packet assembler verifies every candidate again and assigns the answers. Given names
    only sort different-author candidates into namesakes and ordinary negatives. They come
    from the frozen bylines, in the layout of the ORCID person records they replace.

    Args:
        ledger: Frozen identity ledger.
        role: Role that supplies the candidates. Use the role of the study.
        output_dir: Fresh private directory for `controls.parquet` and `orcid-cache`.
        per_block: Most candidates kept from one block.
        seed: Sampling seed.

    Returns:
        Counts of candidates and named identities.

    Raises:
        ValueError: If the role has no scored Gold group.
    """
    rng = Random(seed)
    blocks = ledger.role_blocks(role)
    directories = ledger.evidence.dataset_dirs(blocks)
    pool: list[dict[str, Any]] = []
    names: dict[str, Counter[str]] = defaultdict(Counter)
    for block in blocks:
        scored = ledger.for_block(block).scored()
        groups: dict[str, list[str]] = defaultdict(list)
        for sid in sorted(scored):
            groups[scored[sid]].append(sid)
        orcids = sorted(groups)
        candidates = []
        for query in rng.sample(sorted(scored), min(len(scored), per_block)):
            own = scored[query]
            targets = [[sid for sid in groups[own] if sid != query]]
            if len(orcids) > 1:
                targets.append(groups[rng.choice([orcid for orcid in orcids if orcid != own])])
            candidates += [(query, target) for target in targets if target]
        rng.shuffle(candidates)
        pool += [
            {"block": block, "query_signature_id": query, "target_signature_ids": target}
            for query, target in candidates[:per_block]
        ]
        if not scored:
            continue
        for row in _signature_rows(directories[block], scored, ["signature_id", "author_first"]):
            names[scored[row["signature_id"]]][_normalized(row["author_first"])] += 1
    if not pool:
        raise ValueError(f"No scored Gold group supplies controls for {role}")
    cache = output_dir / "orcid-cache"
    cache.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(pool), output_dir / "controls.parquet")
    for orcid, counts in names.items():
        ranked = [name for name, _ in counts.most_common()]
        # Prefer a spelled-out name. An initial cannot separate namesakes from ordinary negatives.
        value = next((name for name in ranked if len(name.replace(".", "")) > 1), ranked[0])
        record = {
            "status": 200,
            "source": "frozen bylines",
            "person": {"path": f"/{orcid}/person", "name": {"given-names": {"value": value}}},
        }
        (cache / f"{orcid}.json").write_text(json.dumps(record), encoding="utf-8", newline="\n")
    return {"candidates": len(pool), "identities": len(names)}


def main(argv: list[str] | None = None) -> None:
    """Build the control inputs that `scripts.judging.study package` requires."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity-evidence", type=Path, required=True)
    parser.add_argument("--block-role-assignments", type=Path, required=True)
    parser.add_argument("--role", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-block", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    ledger = load_identity_ledger(args.identity_evidence, load_block_roles(args.block_role_assignments))
    counts = build(ledger, args.role, args.output_dir, per_block=args.per_block, seed=args.seed)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
