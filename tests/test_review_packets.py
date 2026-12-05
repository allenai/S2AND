from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from functools import partial
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

from scripts.common.arrow_roots import read_json_object, write_root_manifest
from scripts.common.block_roles import load_block_roles
from scripts.intake.assign_block_roles import BlockSpec, assign_block_roles
from scripts.judging.review_packets import (
    ORCID_REDACTED_TOKEN,
    build_blind_linker_packets,
    build_blind_pair_packets,
    main,
    sanitize_paper_item,
    score_judges,
    validate_blind_packet_records,
)
from tests.helpers import write_arrow_tables_bundle

pytestmark = pytest.mark.tooling
_FIXTURE_DISPLAY_HASH = "a" * 64
_SAME_ORCID = "0000-0002-1694-233X"
_DIFFERENT_ORCID = "0000-0001-5000-0007"
_OTHER_ORCID = "0000-0002-9079-593X"
_ORCID_FINDING = "ORCID pattern found in blind packet text"
_EMAIL_FINDING = "plaintext email found in blind packet text"


def _paper(idx: int, *, snapshot: bool = False) -> dict[str, Any]:
    return {
        "signature_id": f"visibleq:s{idx}",
        "paper_id": f"visiblep:p{idx}",
        "title": f"Paper {idx}" + (" contact a@b.edu" if snapshot else ""),
        "abstract": f"Abstract {idx}" + (" ORCID 000000021694233X" if snapshot else ""),
        "venue": "NeurIPS",
        "year": 2020 + (idx % 5),
        "author_name": f"A. Author{idx}",
        "authors": [{"author_name": f"A. Author{idx}", "author_id": "9999", "decision": "same author"}],
        "affiliations": ["Univ"],
        "coauthors": ["Coauthor X"],
        "author_orcid": _SAME_ORCID,
        "cluster_id": f"cluster_{idx}",
        "cluster_summary": "LEAK",
        "score": 0.99,
    }


@pytest.fixture(scope="module")
def frozen_snapshot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("packet-snapshot")
    records = [_paper(i, snapshot=True) for i in range(112)]
    columns = {field: [record[field] for record in records] for field in records[0]}
    paper_ids, names = columns["paper_id"], columns["author_name"]
    positions, empty = [0] * len(records), [""] * len(records)
    signatures = {
        "signature_id": columns["signature_id"],
        "paper_id": paper_ids,
        "author_position": positions,
        "author_first": names,
        "author_affiliations": columns["affiliations"],
        **dict.fromkeys(("author_middle", "author_last", "author_suffix"), empty),
    }
    papers = {field: columns[field] for field in ("paper_id", "title", "abstract", "venue", "year")}
    embedding = pa.array([[1.0, 0.0]] * len(records), type=pa.list_(pa.float32(), 2))
    tables = {
        "signatures": pa.table(signatures),
        "papers": pa.table({**papers, "journal_name": empty}),
        "paper_authors": pa.table({"paper_id": paper_ids, "position": positions, "author_name": names}),
        "specter": pa.table({"paper_id": paper_ids, "embedding": embedding}),
    }
    datasets = ("a_smith", "a_lee", "b_lee")
    for dataset in datasets:
        write_arrow_tables_bundle(root / dataset, tables)
    write_root_manifest(root, dataset_manifests={dataset: f"{dataset}/manifest.json" for dataset in datasets})
    return root


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _write_verdicts(path: Path, rows: Iterable[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _verdict(row: dict[str, Any], **values: object) -> dict[str, Any]:
    return {"item_id": row["item_id"], "display_sha256": row["display_sha256"], **values}


def _key_row(source: str, *, block: str = "a smith", is_control: bool = False, **values: object) -> dict[str, Any]:
    identity = {"item_id": source, "source_id": source, "display_sha256": _FIXTURE_DISPLAY_HASH}
    return dict(identity, block_key=block, is_control=is_control, **values)


def _write_judge(
    path: Path, rows: list[dict[str, Any]], verdicts: Iterable[dict[str, Any]], packet_type: str = "pair"
) -> tuple[str, Path, Path]:
    key = _write_json(path.with_suffix(".json"), {"packet_type": packet_type, "shards": ["s"], "items": rows})
    return path.name, _write_verdicts(path.with_suffix(".jsonl"), verdicts), key


def _pair(
    source: str, left: int = 1, right: int = 2, block: str = "a smith", *, same: bool = True, **metadata: object
) -> dict[str, Any]:
    right_paper = _paper(right)
    if not same:
        right_paper["author_orcid"] = _DIFFERENT_ORCID
    return dict(source_id=source, block_key=block, paper_a=_paper(left), paper_b=right_paper, metadata=metadata)


def _candidate(key: str, idx: int) -> dict[str, Any]:
    exemplar = _paper(idx)
    return {"candidate_key": key, "member_signature_ids": [exemplar["signature_id"]], "exemplars": [exemplar]}


def _query(source: str, idx: int, candidates: list[dict[str, Any]], block: str = "a smith") -> dict[str, Any]:
    return {"source_id": source, "block_key": block, "query": _paper(idx), "candidates": candidates}


def test_blind_review_hides_corpus_placeholder_years() -> None:
    record = {"item_id": "test", "block_key": "a smith", "paper_a": {"year": " 1800 "}, "paper_b": {"year": 1801}}
    assert validate_blind_packet_records([record], packet_type="pair")
    record["paper_a"] = sanitize_paper_item(record["paper_a"])
    assert record["paper_a"] == {"year": None}
    assert sanitize_paper_item(record["paper_b"]) == {"year": 1801}
    assert validate_blind_packet_records([record], packet_type="pair") == []


def test_build_blind_pair_packets_strips_leaks_isolates_key_and_stratifies_controls(
    tmp_path: Path, frozen_snapshot: Path
) -> None:
    items = [_pair(f"src_{i}", 2 * i, 2 * i + 1, block="a_smith") for i in range(12)]
    for item in items:
        item["paper_a"]["title"] = "Caller title"
    controls = [
        _pair(f"ctrl_{i}", 100 + 2 * i, 101 + 2 * i, block="a_smith", same=bool(i % 2), gold_label=i % 2)
        for i in range(6)
    ]
    build = partial(
        build_blind_pair_packets,
        items=items,
        control_items=controls,
        control_seed=999,
        control_fraction=0.2,
        max_items_per_shard=5,
        snapshot=frozen_snapshot,
    )
    out, key = tmp_path / "pair_packets_pass1", tmp_path / "private" / "pass1_key.json"
    summary = build(output_dir=out, answer_key_path=key, seed=101)
    assert (summary["total_items"], summary["control_items"], summary["shard_count"]) == (15, 3, 3)
    assert not (out / "answer_key.json").exists()
    assert key.is_file()
    rows = read_json_object(key)["items"]
    by_id = {row["item_id"]: row for row in rows}
    assert sorted(Counter(row["metadata"]["gold_label"] for row in rows if row["is_control"]).values()) == [1, 2]
    secrets = (_SAME_ORCID, "000000021694233X", "visibleq:", "author_id", "cluster_summary", "a@b.edu", "Caller title")
    all_records = []
    for rel in summary["shards"]:
        raw_text = (out / rel).read_text(encoding="utf-8")
        assert not {value for value in secrets if value in raw_text}
        assert ORCID_REDACTED_TOKEN in raw_text
        records = [json.loads(line) for line in raw_text.splitlines()]
        assert all(rec["paper_a"]["authors"] == [rec["paper_a"]["author_name"]] for rec in records)
        assert sum(by_id[rec["item_id"]]["is_control"] for rec in records) == 1
        all_records.extend(records)
    assert validate_blind_packet_records(all_records, packet_type="pair") == []

    # Change the presentation seed to verify the control seed fixes the selected IDs.
    key2 = tmp_path / "private" / "pass2_key.json"
    build(output_dir=tmp_path / "pair_packets_pass2", answer_key_path=key2, seed=202)
    assert {row["source_id"] for row in rows if row["is_control"]} == {
        row["source_id"] for row in read_json_object(key2)["items"] if row["is_control"]
    }


def test_pair_packet_rejects_invalid_output_paths(tmp_path: Path) -> None:
    output = tmp_path / "packet"
    items = [_pair("natural")]
    with pytest.raises(ValueError, match="must be outside the blind packet directory"):
        build_blind_pair_packets(items=items, output_dir=output, answer_key_path=output / "key.json")
    output.mkdir()
    with pytest.raises(FileExistsError, match="requires a fresh output directory"):
        build_blind_pair_packets(items=items, output_dir=output)


def test_build_blind_linker_packets_validates_and_assigns_slots(tmp_path: Path, frozen_snapshot: Path) -> None:
    queries = [
        _query(f"q_{i}", i, [_candidate(f"cand_{i}_a", 50 + i), _candidate(f"cand_{i}_b", 60 + i)], "b_lee")
        for i in range(6)
    ]
    out = tmp_path / "linker_packets"
    summary = build_blind_linker_packets(
        queries=queries, output_dir=out, seed=7, max_items_per_shard=4, control_fraction=0, snapshot=frozen_snapshot
    )
    assert summary["shard_count"] == 2
    assert Path(summary["answer_key_path"]).is_file()

    records = [
        json.loads(line) for rel in summary["shards"] for line in (out / rel).read_text(encoding="utf-8").splitlines()
    ]
    assert validate_blind_packet_records(records, packet_type="linker") == []
    assert all([c["candidate_slot"] for c in rec["candidates"]] == ["C1", "C2"] for rec in records)


def test_blind_pair_validator_reports_top_level_and_nested_violations_together() -> None:
    record = {
        "item_id": "pair_1",
        "block_key": "a_smith",
        "model_score": 0.9,
        "paper_a": {"authors": [{"identity": "0000000218250097", "decision": "same author"}]},
        "paper_b": {"title": "Contact foo@bar.edu", "abstract": "Mail foo [at] bar [dot] edu"},
    }
    findings = validate_blind_packet_records([record], packet_type="pair")
    assert "records[0]: disallowed top-level keys ['model_score']" in findings
    assert "records[0].paper_a.authors: must be a list of plain strings" in findings
    assert f"records[0].paper_a.authors[0].identity: {_ORCID_FINDING}" in findings
    assert "records[0].paper_a.authors[0].decision: forbidden key" in findings
    assert f"records[0].paper_b.title: {_EMAIL_FINDING}" in findings
    assert f"records[0].paper_b.abstract: {_EMAIL_FINDING}" in findings


@pytest.fixture
def home_roles_path(tmp_path: Path) -> Path:
    home = BlockSpec("a smith", 5, frozenset({_SAME_ORCID, _DIFFERENT_ORCID, _OTHER_ORCID}))
    sealed = BlockSpec("b smith", 2, frozenset({_SAME_ORCID}))
    assignments = assign_block_roles(
        [home, sealed],
        {"gate_thresh": 1, "final_test": 1},
        pinned_roles={"a smith": "gate_thresh", "b smith": "final_test"},
    )
    return _write_json(tmp_path / "roles.json", assignments)


def test_review_controls_require_home_role_and_keep_other_mentions_blind(
    tmp_path: Path, frozen_snapshot: Path, home_roles_path: Path
) -> None:
    item = _pair("natural", same=False)
    gold_paper = item["paper_b"]
    controls = [
        {**item, "source_id": "outside_home"},
        {**item, "source_id": "inside_home", "paper_a": gold_paper, "metadata": {"gold_label": 1}},
        {**item, "source_id": "different", "paper_a": {**gold_paper, "author_orcid": _OTHER_ORCID}},
        {**item, "source_id": "unscored", "paper_a": {**gold_paper, "scored": False}},
        {**item, "source_id": "sealed", "block_key": "b smith", "paper_b": item["paper_a"]},
    ]
    result = build_blind_pair_packets(
        items=[item],
        control_items=controls,
        output_dir=tmp_path / "packets",
        block_roles=load_block_roles(home_roles_path),
        allowed_roles={"gate_thresh"},
        control_fraction=0.5,
        snapshot=frozen_snapshot,
    )
    assert result["excluded_controls"] == 3
    rows = read_json_object(Path(result["answer_key_path"]))["items"]
    assert {row["source_id"] for row in rows} == {"natural", "inside_home", "different"}


def test_score_reports_controls_decided_share_and_directional_skew(tmp_path: Path, frozen_snapshot: Path) -> None:
    make_item = partial(_pair, block="a lee", stratum="giant")
    items = [make_item(source, gold_label=None) for source in ("first", "second", "third")]
    controls = [make_item("true_same", gold_label=1), make_item("true_different", same=False, gold_label=0)]
    natural = {"first": "same", "second": "different"}
    verdicts_by_family = {
        "sol": dict(natural, third="insufficient_evidence", true_same="same", true_different="same"),
        "claude": dict(natural, true_same="different", true_different="different"),
    }
    arguments = ["score"]
    for idx, (family, verdicts) in enumerate(verdicts_by_family.items()):
        report = build_blind_pair_packets(
            items=items,
            control_items=controls,
            output_dir=tmp_path / family,
            control_fraction=0.4,
            seed=100 + idx,
            control_seed=10,
            max_items_per_shard=3,
            snapshot=frozen_snapshot,
        )
        answer_key = Path(report["answer_key_path"])
        rows = read_json_object(answer_key)["items"]
        votes = [_verdict(row, verdict=verdicts[row["source_id"]]) for row in rows if row["source_id"] in verdicts]
        path = _write_verdicts(tmp_path / f"{family}.jsonl", votes)
        arguments.extend(["--judge", family, str(path), str(answer_key)])
    result_path = tmp_path / "score.json"
    assert main([*arguments, "--output-json", str(result_path)]) == 0
    summary = read_json_object(result_path)
    for judge, skew, missing in zip(summary["judges"], (1, -1), (0, 1), strict=True):
        metrics = judge["by_stratum"]["giant"]
        assert len(judge["by_shard"]) == 2
        assert sorted(report["control_accuracy"] for report in judge["by_shard"].values()) == [0, 1]
        assert metrics["decided_share"] == 0.8
        assert metrics["false_same_minus_false_different"] == skew
        assert metrics["missing"] == missing
    agreement = summary["cross_family_agreement"][0]
    assert agreement["paired_verdict_share"] == pytest.approx(2 / 3)
    assert agreement["both_decided_share"] == pytest.approx(2 / 3)
    assert agreement["agreement"] == 1
    assert agreement["cohen_kappa"] == 1
    assert agreement["by_task"]["pair"]["giant"]["paired_verdicts"] == 2


def test_score_aligns_linker_slots_across_packet_orders(tmp_path: Path, frozen_snapshot: Path) -> None:
    item = _query("real_query", 1, [_candidate("a", 2), _candidate("b", 3)])
    judges, orders = [], []
    for family, seed in (("sol", 1), ("claude", 5)):
        summary = build_blind_linker_packets(
            queries=[item], output_dir=tmp_path / family, seed=seed, control_fraction=0, snapshot=frozen_snapshot
        )
        key_path = Path(summary["answer_key_path"])
        (record,) = read_json_object(key_path)["items"]
        slots = record["slot_to_candidate_key"]
        orders.append(slots)
        verdicts = {slot: "same" if key == "a" else "different" for slot, key in slots.items()}
        path = _write_verdicts(tmp_path / f"{family}.jsonl", [_verdict(record, candidate_verdicts=verdicts)])
        judges.append((family, path, key_path))
    assert orders[0] != orders[1]
    assert score_judges(judges)["cross_family_agreement"][0]["agreement"] == 1.0


def test_judge_scores_whole_control_requests_and_natural_agreement(tmp_path: Path) -> None:
    judges = []
    slots = {f"S{i}": f"c{i}" for i in range(25)}
    key_row = partial(_key_row, block="a ross", shard="s")
    control = _key_row(
        "control",
        block="a ross",
        shard="s",
        is_control=True,
        metadata={"gold_candidate_keys": ["c0"], "stratum": "giant"},
        slot_to_candidate_key=slots,
    )
    natural = key_row("natural", metadata={"stratum": "giant"}, slot_to_candidate_key={"S0": "c0", "S1": "c1"})
    for family in ("sol", "claude"):
        empty_sources = ("empty", "extra") if family == "sol" else ("empty",)
        zero = [key_row(source, metadata={"stratum": "giant"}, slot_to_candidate_key={}) for source in empty_sources]
        choices = {"S0": "different" if family == "sol" else "cannot_tell", "S1": "cannot_tell"}
        verdicts = [
            _verdict(control, candidate_verdicts=dict.fromkeys(slots, "different")),
            _verdict(natural, candidate_verdicts=choices),
        ]
        judges.append(_write_judge(tmp_path / family, [control, natural, *zero], verdicts, packet_type="linker"))

    report = score_judges(judges)
    metrics = report["judges"][0]["by_stratum"]["giant"]
    assert metrics["control_accuracy"] == 0.96
    assert metrics["control_request_accuracy"] == 0
    assert metrics["same_control_accuracy"] == 0
    assert metrics["different_control_accuracy"] == 1
    assert metrics["zero_candidate_requests"] == 2
    assert metrics["passes_control_bar"] is False
    comparison = report["cross_family_agreement"][0]
    assert comparison["missing_request_keys"]["claude"] == [("linker", "a ross", "extra")]
    assert comparison["planned_zero_candidate_requests"] == 2
    agreement = comparison["by_task"]["linker"]["giant"]
    assert agreement["overlap"] == 4
    assert agreement["both_decided"] == 0
    assert agreement["cohen_kappa"] is None
    assert agreement["decided_vs_abstain"] == 1
    assert agreement["agreement_including_abstentions"] == 0.5


@pytest.fixture
def packet_roles_path(tmp_path: Path) -> Path:
    identities = frozenset({_SAME_ORCID, _DIFFERENT_ORCID})
    payload = assign_block_roles([BlockSpec("a smith", 20, identities)], {"gate_thresh": 1})
    return _write_json(tmp_path / "role_assignments.json", payload)


def test_packet_rejects_natural_item_outside_allowed_roles(tmp_path: Path, home_roles_path: Path) -> None:
    with pytest.raises(ValueError, match="^Block 'b smith' is outside the allowed packet roles$"):
        build_blind_pair_packets(
            items=[_pair("natural", block="b smith", same=False)],
            output_dir=tmp_path / "rejected",
            block_roles=load_block_roles(home_roles_path),
            allowed_roles={"gate_thresh"},
        )


@pytest.mark.parametrize(
    ("packet_type", "message"),
    [
        ("pair", "^Control 'control' gold_label contradicts its verified ORCIDs$"),
        ("linker", "^Control 'control' gold_candidate_keys contradict verified ORCIDs$"),
    ],
    ids=["pair", "linker"],
)
def test_controls_reject_conflicting_orcids(
    tmp_path: Path, packet_roles_path: Path, packet_type: str, message: str
) -> None:
    pair = _pair("control", same=False, gold_label="same")
    if packet_type == "pair":
        build = partial(build_blind_pair_packets, items=[{**pair, "source_id": "natural"}], control_items=[pair])
    else:
        candidate = _candidate("different", 2)
        candidate["exemplars"][0]["author_orcid"] = _DIFFERENT_ORCID
        query = dict(_query("control", 1, [candidate]), metadata={"gold_candidate_keys": ["different"]})
        build = partial(
            build_blind_linker_packets, queries=[{**query, "source_id": "natural"}], control_queries=[query]
        )
    with pytest.raises(ValueError, match=message):
        build(
            output_dir=tmp_path / "packet",
            block_roles=load_block_roles(packet_roles_path),
            allowed_roles={"gate_thresh"},
            control_fraction=0.5,
        )


def test_packet_control_selection_balances_class_and_score_band(
    tmp_path: Path, frozen_snapshot: Path, packet_roles_path: Path
) -> None:
    items = [_pair(f"natural-{i}") for i in range(4)]
    controls = [
        _pair(f"control-{band}-{i}", same=i != 9, gold_label=int(i != 9), score_band_v14=band)
        for band in ("low", "high")
        for i in range(10)
    ]
    items_path = _write_json(tmp_path / "items.json", items)
    controls_path = _write_json(tmp_path / "controls.json", controls)
    directory, answer_key = tmp_path / "packet", tmp_path / "answer.json"
    args = [
        "build",
        "--packet-type=pair",
        f"--items-json={items_path}",
        f"--output-dir={directory}",
        f"--controls-json={controls_path}",
        f"--answer-key-path={answer_key}",
        f"--block-role-assignments={packet_roles_path}",
        f"--snapshot={frozen_snapshot}",
        "--allowed-role=gate_thresh",
        "--control-fraction=0.5",
        "--control-seed=12",
        "--balance-controls-by-score-band",
    ]
    assert main(args) == 0
    rows = read_json_object(answer_key)["items"]
    selected = [item["metadata"] for item in rows if item["is_control"]]
    assert Counter((row["score_band_v14"], row["gold_label"]) for row in selected) == dict.fromkeys(
        (("low", 0), ("low", 1), ("high", 0), ("high", 1)), 1
    )
    public = "".join(path.read_text(encoding="utf-8") for path in directory.rglob("*.jsonl"))
    assert "score_band_v14" not in public


def test_pair_packet_rejects_insufficient_controls(tmp_path: Path) -> None:
    items = [_pair(f"natural-{i}") for i in range(5)]
    controls = [_pair(f"same-{i}") for i in range(10)]
    controls.append(_pair("different", same=False))
    with pytest.raises(ValueError, match="Insufficient balanced controls: selected 2, needed 5"):
        build_blind_pair_packets(items=items, control_items=controls, control_fraction=0.5, output_dir=tmp_path / "out")


def test_judge_coverage_requires_matching_natural_keys(tmp_path: Path) -> None:
    judges = []
    controls = [_key_row(f"control-{i}", is_control=True, metadata={"gold_label": int(i != 9)}) for i in range(10)]
    for family in ("sol", "claude"):
        records = [*controls, _key_row("item-1")]
        if family == "sol":
            records.append(_key_row("item-2"))
        verdicts = (_verdict(row, verdict="same") for row in records)
        judges.append(_write_judge(tmp_path / family, records, verdicts))
    report = score_judges(judges)
    agreement = report["cross_family_agreement"][0]
    assert agreement["overlap"] == 2
    assert agreement["unresolved_share"] == 0.5
    assert agreement["missing_natural_keys"]["claude"] == [("pair", "a smith", "item-2", "")]
    assert agreement["natural_key_coverage"] == 0.5
    metrics = report["judges"][0]["overall"]
    assert metrics["control_request_accuracy"] == 0.9
    assert metrics["lower_control_class_accuracy"] == 0.0
    assert not metrics["passes_control_bar"]


def test_score_judges_rejects_mismatched_strata(tmp_path: Path) -> None:
    judges = []
    for family, stratum in (("left", "small"), ("right", "giant")):
        record = _key_row("source", metadata={"stratum": stratum})
        judges.append(_write_judge(tmp_path / family, [record], [_verdict(record, verdict="same")]))
    with pytest.raises(ValueError, match="Mismatched strata for jointly judged item"):
        score_judges(judges)
