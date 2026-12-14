"""Release diagnostics, paired sampling and blind review with tiny local inputs."""

from __future__ import annotations

import json
from argparse import Namespace
from itertools import combinations
from pathlib import Path
from random import Random
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.common.identity_ledger import IdentityLedger
from scripts.common.release_evidence import paired_replays
from scripts.eps.changes import add_marginal_merges, draw_changes
from scripts.judging import controls, draw, review_packets, scoring, study, upgrade
from scripts.judging.review_packets import Question
from tests.test_v15_stage_zero import packet_inputs as packet_inputs

pytestmark = pytest.mark.tooling


def _json(path: Path, data: Any) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _votes(path: Path, votes: dict[int, str]) -> Path:
    path.write_text(
        "".join(json.dumps({"item": i, "verdict": v, "confidence": "high"}) + "\n" for i, v in votes.items())
    )
    return path


def test_two_cost_rules_and_undecided_switch() -> None:
    assert scoring.paired_cost({"pair": "undecided"}, "join", "primary") == 0.5
    assert scoring.paired_cost({"pair": "same"}, "split", "primary") == 1
    assert scoring.paired_cost({"pair": "different"}, "split", "primary") == -2
    assert scoring.paired_cost({"candidate": "same"}, "candidate", "primary") == -0.25
    assert scoring.paired_cost({"incumbent": "different"}, "incumbent", "primary") == -1
    votes = {"candidate": "undecided", "incumbent": "same"}
    assert scoring.paired_cost(votes, "switch", "primary") == 0.5
    assert scoring.paired_cost(votes, "switch", "wrong") == 1
    assert scoring.paired_cost(votes, "switch", "excluded") is None


def test_paired_block_weights_keep_agreements_and_hold_missing_views() -> None:
    design = {
        "study": "linker",
        "seed": 17,
        "unpaired": [],
        "population": {"full": {b: {"agreement": 90, "decisions": 100} for b in ("a", "b")}, "initial_only": {}},
    }
    rows = [
        {
            "block": b,
            "direction": "switch",
            "inclusion_probability": 0.1,
            "view": "full",
            "votes": {"candidate": "same", "incumbent": "different"},
        }
        for b in ("a", "b")
    ]
    report = scoring.paired_report(design, rows)
    assert report["views"]["full"]["estimates"]["primary"]["delta_per_100"] == pytest.approx(-10)
    assert report["status"] == "hold"
    design["population"]["initial_only"] = {"giant": {"agreement": 3, "decisions": 3}}
    assert scoring.paired_report(design, rows)["status"] == "clear"
    for row in rows:
        row["votes"] = {"candidate": "different", "incumbent": "same"}
    assert scoring.paired_report(design, rows)["status"] == "stop"


def test_isotonic_uses_inclusion_probabilities_and_supported_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scoring, "DRAWS", 100)
    design = {"score_edges": [0.5], "seed": 5, "min_blocks": 2, "min_labels": 3, "min_band": 2}
    rows = [
        {"block": b, "score": x, "inclusion_probability": p, "votes": {"choice": v}}
        for b in ("a", "b")
        for x, p, v in ((0.2, 0.1, "same"), (0.3, 1.0, "different"), (0.8, 1.0, "same"))
    ]
    report = scoring._curve(rows, design, "primary")
    assert report["cutoff"] == 0.2
    assert report["curve"][0]["correctness"] == pytest.approx(10 / 11)
    assert scoring._curve(rows, {**design, "min_blocks": 3}, "primary")["cutoff"] is None
    for row in rows:
        row["votes"] = {"choice": "undecided"}
    assert scoring._curve(rows, design, "primary")["cutoff"] is None


def test_cutoff_warns_about_sparse_tail_without_identifying_blocks_or_changing_the_gate(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(scoring, "DRAWS", 20)
    design = {"score_edges": [0.5], "seed": 5, "min_blocks": 2, "min_labels": 3, "min_band": 2}
    rows = [
        {"view": v, "block": b, "score": x, "inclusion_probability": 1.0, "votes": {"choice": verdict}}
        for v in ("full", "initial_only")
        for b, x, verdict in (
            ("private-a", 0.6, "different"),
            ("private-b", 0.7, "different"),
            ("private-a", 0.9, "same"),
        )
    ]
    result = scoring.cutoff_report({"design": design}, rows)
    assert result["status"] == "ready" and result["cutoffs"]["full"] == 0.9
    assert "full" in caplog.text and "private-" not in caplog.text
    caplog.clear()
    for row in rows:
        row["votes"] = {"choice": "same"}
    assert scoring.cutoff_report({"design": design}, rows)["status"] == "ready"
    assert not caplog.text


def test_sample_precedes_reuse_and_second_changed_frame_holds() -> None:
    design = {"seed": 42, "per_band": 2, "score_edges": [0.5], "max_shown": 1}

    def sample(n: int, changed: str | None = None) -> dict[str, Any]:
        report = {
            "study": "cutoff",
            "role": "gate_thresh",
            "cells": {},
            "decisions": [],
            "ledger": {},
            "request_sha256": "same",
            "design_sha256": "same",
            "grid": [0.4, 0.5],
        }
        choices = [
            {
                **draw._decision("a ross", str(i), "full", {"choice": ["one", "two"]}, design),
                "stratum": "full/0",
                "score": 0.33 if str(i) == changed else 0.3,
            }
            for i in range(n)
        ]
        draw._sample(iter(choices), report, design)
        return report

    old = sample(4)
    first = {**old, "round": 1, "status": "ready"}
    unchanged = sample(4)
    draw._check_frame(unchanged, first)
    assert unchanged["status"] == "stable"
    # Unsampled changes also invalidate the frame. Alter evidence that the draw did not include.
    unsampled = next(str(i) for i in range(4) if str(i) not in {d["query_signature_id"] for d in old["decisions"]})
    shifted = sample(4, changed=unsampled)
    draw._check_frame(shifted, first)
    assert shifted["decisions"] == old["decisions"] and shifted["status"] == "draw"
    new = sample(5)
    draw._check_frame(new, first)
    assert new["status"] == "draw" and new["changed_views"] == ["full"]
    before, after = ({study._evidence(r) for r in d["decisions"]} for d in (old, new))
    assert before & after
    assert all(r["inclusion_probability"] == 0.4 for r in new["decisions"])
    changed = sample(6)
    draw._check_frame(changed, {**new, "status": "ready"})
    assert changed["status"] == "hold"
    assert draw._allocate({"a": 80, "b": 4, "c": 1}, 15, 4) == {"a": 10, "b": 4, "c": 1}


@pytest.mark.parametrize("packet_inputs", ["dev_test"], indirect=True)
def test_marginal_review_preserves_multipaper_controls(
    tmp_path: Path, packet_inputs: tuple[str, IdentityLedger]
) -> None:
    block, ledger = packet_inputs
    gold = ledger.for_block(block).scored()
    prior = {**dict.fromkeys(gold, "first"), **dict.fromkeys(["21-0", "22-0", "23-0", "24-0"], "second")}
    candidate = {block: dict.fromkeys(prior, "merged")}
    eligible = {block: set(prior)}
    data = draw_changes(candidate, {block: prior}, {block: gold}, eligible, seed=42, per_cell=12)
    add_marginal_merges(data, candidate, {block: prior}, eligible)
    cache = tmp_path / "cache"
    cache.mkdir()
    for oid in set(gold.values()):
        _json(cache / f"{oid}.json", {"status": 200, "person": {"name": {"given-names": {"value": "Alex"}}}})
    pool = tmp_path / "pool.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"block": block, "query_signature_id": query, "target_signature_ids": ["14-0", "31-0"]}
                for query in ("11-0", "13-0")
            ]
        ),
        pool,
    )
    args = Namespace(
        draw=_json(tmp_path / "draw.json", {**data, **ledger.bindings}),
        protocol=_json(tmp_path / "protocol.json", {"study_id": "dev", "families": ["a", "b"], "max_items": 20}),
        orcid_cache=cache,
        controls=pool,
        output_dir=tmp_path / "blind",
        key=tmp_path / "key.json",
        previous=None,
    )
    with pytest.raises(ValueError):
        study.package(args, ledger)
    assert not args.output_dir.exists() and not args.key.exists()
    rows = pq.read_table(pool).to_pylist()
    rows[1]["target_signature_ids"].append("11-0")
    pq.write_table(pa.Table.from_pylist(rows), pool)
    study.package(args, ledger)
    items = json.loads(args.key.read_bytes())["items"].values()
    assert {len(q["shown_group_signature_ids"]) for q in items if q["gold_verdict"]} == {2, 3}


def test_missing_query_affiliation_needs_a_comparable_control() -> None:
    sample = Question("block", "a", ("b",), ("b",), "join")
    control = Question("block", "c", ("d",), ("d",), "control_same", gold_verdict="same")
    with pytest.raises(ValueError):
        review_packets._check_control_coverage(
            [sample, control], [({"affiliations": []}, [{}]), ({"affiliations": ["Institute"]}, [{}])]
        )


@pytest.mark.parametrize("packet_inputs", ["dev_test"], indirect=True)
def test_blind_package_retries_controls_and_wrong_role(
    tmp_path: Path, packet_inputs: tuple[str, IdentityLedger]
) -> None:
    block, ledger = packet_inputs
    view = ledger.for_block(block)
    gold = view.scored()
    ids = sorted(sid for sid in view.rows if view.eligibility(sid).fit_ok)
    candidate = {block: dict.fromkeys(ids, "joined")}
    incumbent = {block: {sid: sid for sid in ids}}
    data = draw_changes(candidate, incumbent, {block: gold}, {block: set(ids)}, seed=42)
    data.update(ledger.bindings)
    path = _json(tmp_path / "draw.json", data)
    cache = tmp_path / "cache"
    cache.mkdir()
    for i, oid in enumerate(sorted(set(gold.values()))):
        _json(cache / f"{oid}.json", {"status": 200, "person": {"name": {"given-names": {"value": f"Alex {i}"}}}})
    controls = tmp_path / "pool.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [{"block": block, "query_signature_id": a, "target_signature_ids": [b]} for a, b in combinations(gold, 2)]
        ),
        controls,
    )
    protocol = _json(tmp_path / "protocol.json", {"study_id": "dev", "families": ["first", "other"], "max_items": 100})
    args = Namespace(
        draw=path,
        protocol=protocol,
        orcid_cache=cache,
        controls=controls,
        output_dir=tmp_path / "blind",
        key=tmp_path / "key.json",
        previous=None,
    )
    _json(path, {**data, "role": "final_test"})
    with pytest.raises(ValueError):
        study.package(args, ledger)
    _json(path, data)
    saved_protocol = json.loads(protocol.read_bytes())
    _json(protocol, {**saved_protocol, "max_items": len(data["decisions"])})
    with pytest.raises(ValueError):
        study.package(args, ledger)  # No room for the required controls.
    assert not args.output_dir.exists()
    _json(protocol, saved_protocol)
    with pytest.raises(ValueError):
        study.package(Namespace(**(vars(args) | {"key": args.output_dir / "key.json"})), ledger)
    counts = study.package(args, ledger)
    assert counts["new_items"] == len(data["decisions"]) and counts["carried_decisions"] == 0
    key = json.loads(args.key.read_bytes())
    body = (args.output_dir / "package.md").read_text(encoding="utf-8")
    assert {p.name for p in args.output_dir.iterdir()} == {"package.md"}
    assert all(secret not in body for secret in ("control_", "stratum", "inclusion_probability", *ids, *gold.values()))
    votes = {int(i): item["gold_verdict"] or "same" for i, item in key["items"].items()}
    first = next(int(i) for i, item in key["items"].items() if item["gold_verdict"] is None)
    first_path = _votes(tmp_path / "one.jsonl", {**votes, first: "cannot_tell"})
    second_path = _votes(tmp_path / "two.jsonl", votes)
    evaluate = Namespace(
        draw=path,
        key=args.key,
        packet=args.output_dir / "package.md",
        judge=[("first", str(first_path)), ("other", str(second_path))],
        medium=[],
        output_dir=tmp_path / "incomplete",
    )
    with pytest.raises(ValueError):
        study.score(evaluate)
    evaluate.medium = [("first", str(_votes(tmp_path / "retry.jsonl", {first: "same"})))]
    evaluate.output_dir = tmp_path / "complete"
    report = study.score(evaluate)
    assert report["controls"]["passed"]
    assert report["missing_gold"]["join"]["estimates"]["primary"]["delta_per_100"] == pytest.approx(-100)
    _votes(second_path, dict.fromkeys(votes, "same"))
    evaluate.output_dir = tmp_path / "failed"
    failure = study.score(evaluate)
    assert failure["status"] == "hold" and "missing_gold" not in failure


def test_undecided_weight_larger_than_its_block_does_not_subtract_other_decisions() -> None:
    # A small block supplies one of two items drawn from a common 20-decision cell.
    design = {
        "study": "linker",
        "seed": 17,
        "unpaired": [],
        "population": {
            "full": {"small": {"decisions": 1}, "large": {"decisions": 29, "agreement": 10}},
            "initial_only": {"giant": {"decisions": 3, "agreement": 3}},
        },
    }
    rows = [
        {"block": b, "direction": "candidate", "inclusion_probability": 0.1, "view": "full", "votes": {"candidate": v}}
        for b, v in (("small", "undecided"), ("large", "different"))
    ]
    report = scoring.paired_report(design, rows)
    excluded = report["views"]["full"]["estimates"]["excluded"]
    assert excluded["delta_per_100"] == 50
    assert excluded["interval95"] is None
    assert report["status"] == "hold"


def test_linker_holds_sparse_or_concentrated_evidence_even_when_all_decisive_votes_favor_it() -> None:
    def result(blocks: list[str], weights: list[int], decisive: int, agreements: int = 0) -> dict[str, Any]:
        counts = {str(i): {"decisions": 1, "agreement": 1} for i in range(agreements)}
        rows = []
        for i, (block, weight) in enumerate(zip(blocks, weights, strict=True)):
            counts.setdefault(block, {"decisions": 0})["decisions"] += weight
            rows.append(
                {
                    "block": block,
                    "view": "full",
                    "inclusion_probability": 1 / weight,
                    "votes": {"incumbent": "different" if i < decisive else "undecided"},
                    "direction": "incumbent",
                }
            )
        population = {"full": counts, "initial_only": {"g": {"decisions": 1, "agreement": 1}}}
        return scoring.paired_report({"study": "linker", "seed": 42, "population": population, "unpaired": []}, rows)

    sparse = result(list("abc") * 6, [1] * 18, 1)
    assert sparse["status"] == "hold"
    assert sparse["views"]["full"]["estimates"]["excluded"]["interval95"] is None
    assert result(["a", "a"], [1, 1], 2, agreements=1)["status"] == "hold"
    assert result(["a", "b"], [1, 1], 2, agreements=18)["status"] == "hold"
    assert result(list("abcde"), [1, 1, 1, 1, 20], 4)["status"] == "hold"
    assert result(list("abcdabcdx"), [10] * 4 + [1] * 5, 4)["status"] == "hold"
    assert result(list("abcdabcd"), [1] * 8, 4)["status"] == "clear"


def test_linker_support_warning_distinguishes_concentration_from_parity(caplog: pytest.LogCaptureFixture) -> None:
    # Changes in two of three blocks cannot reach the registered bootstrap floor at this seed.
    full = {"a": {"decisions": 1}, "b": {"decisions": 1}, "c": {"decisions": 1, "agreement": 1}}
    population = {"full": full, "initial_only": {b: {"decisions": 1, "agreement": 1} for b in ("g", "h")}}
    rows = [{"block": b, "view": "full"} for b in ("a", "b")]
    panel = {"population": population, "decisions": rows, "seed": 42}
    scoring.warn_linker_support(panel)
    assert "full" in caplog.text and "initial_only" not in caplog.text
    caplog.clear()
    full["c"]["agreement"] = 0
    rows.append({"block": "c", "view": "full"})
    scoring.warn_linker_support(panel)
    assert not caplog.records
    population["initial_only"]["h"] = {}
    scoring.warn_linker_support(panel)
    assert "initial_only" in caplog.text
    caplog.clear()
    population["initial_only"].clear()
    scoring.warn_linker_support(panel)
    assert "initial_only" in caplog.text


def test_drift_draw_reuses_one_blind_question_and_counts_events_separately(tmp_path: Path) -> None:
    from scripts.eps.changes import add_marginal_merges

    # Two singleton fragments yield an identical blind question in both draws.
    prior = {"b": {"1": "a", "2": "b", "3": "c", "4": "c", "5": "d", "6": "e"}}
    new = {"b": dict.fromkeys(prior["b"], "z")}
    eligible = {"b": set(prior["b"]) - {"6"}}
    data = draw_changes(new, prior, {"b": {}}, eligible, seed=123)
    original = list(data["decisions"])
    add_marginal_merges(data, new, prior, eligible)
    panel = study._draw(_json(tmp_path / "sample.json", data))
    marginal = panel["marginal_merges"]
    assert marginal["eligible"] == 6 and marginal["excluded"] == 4
    # Three shared singleton questions and three distinct group questions.
    assert len(set(marginal["decision_indices"])) == 6
    assert len(panel["decisions"]) == len(original) + 3
    rows = [
        {**r, "votes": {"pair": "different" if r["direction"] == "marginal" else "same"}} for r in panel["decisions"]
    ]
    scored = scoring.paired_report(panel, rows)
    assert scored["missing_gold"]["overall"]["drawn"] == len(original)
    assert scored["marginal_merges"]["wrong_rate"] == 0.5
    assert not scored["marginal_merges"]["passed"]

    # A failed card only owes the merge review. Preserve the event population without ordinary pair votes.
    drift = draw_changes(new, prior, {"b": {}}, eligible, seed=123, marginal_only=True)
    assert len(drift["decisions"]) == marginal["eligible"]
    assert all(item["direction"] == "marginal" for item in drift["decisions"])
    check = scoring.paired_report(drift, [{**r, "votes": {"pair": "same"}} for r in drift["decisions"]])
    assert "missing_gold" not in check and check["marginal_merges"]["decisive"] == 6


def test_marginal_consensus_needs_a_supported_bound_and_never_uses_split_cost() -> None:
    def check(n: int, wrong: int) -> dict[str, Any]:
        rows = [
            {"votes": {"pair": v}} for v in ["different"] * wrong + ["same"] * (n - wrong) + ["undecided"] * (60 - n)
        ]
        return scoring._marginal_merges({"eligible": 5000, "decision_indices": list(range(60))}, rows)

    assert check(60, 7)["passed"]
    weak = check(20, 2)
    assert weak["wrong_rate"] < 0.15 and weak["wilson95"][1] > 0.25 and not weak["passed"]
    assert not check(0, 0)["passed"]


def test_upgrade_includes_flagged_profiles_and_preserves_each_draws_pair_weights() -> None:
    # The middle block has a flagged 260 + 10 + 10 split. One endpoint is restricted and two have Gold.
    base = {b: {str(i): str(i) for i in range(n)} for b, n in (("a", 6), ("b", 1001), ("c", 15001))}
    candidate = {b: ids | {"0": "1", "2": "1"} for b, ids in base.items()}
    deployed = {b: ids | {"0": "1"} for b, ids in base.items()}
    reverse = {b: ids | {"3": "4"} for b, ids in base.items()}
    candidate["b"].update({str(i): str(min(i // 10, 2)) for i in range(280)})
    for arm in (deployed, reverse):
        arm["b"].update(dict.fromkeys(map(str, range(280)), "all"))
    eligible = {b: set(ids) for b, ids in base.items()}
    eligible["b"].remove("0")
    gold = {"a": {}, "b": {"1": "x", "11": "x"}, "c": {}}
    design = {"seed": 17, "per_cell": 2}
    arms = {"candidate": candidate, "deployment": deployed, "reverse": reverse}
    data = upgrade._comparisons(arms, gold, eligible, design)
    assert data["status"] == "draw" and not data["shared_reference"]
    first, second = data["comparisons"].values()
    cell = first["cells"]["split/1001-15000"]
    assert (cell["flagged"], cell["excluded"], cell["same"], cell["missing"]) == (5300, 270, 1, 5029)
    assert cell["inclusion_probability"] == 2 / 5029
    a, b = ({r["decision"]: r["inclusion_probability"] for r in f["sample"]} for f in (first, second))
    assert any(a[i] == 1 and b[i] == 2 / 3 for i in a.keys() & b.keys())
    assert len(data["decisions"]) == len(a.keys() | b.keys())
    votes = [{**r, "votes": {"pair": "same" if r["direction"] == "join" else "different"}} for r in data["decisions"]]
    draw_data = {**data, "study": "upgrade"}
    passed = scoring.paired_report(draw_data, votes)
    assert passed["status"] == "clear"
    primary = passed["comparisons"]["deployment"]["estimates"]["primary"]
    assert primary["delta_per_100"] == pytest.approx(-100 * (4 + 2 * 5029) / (4 + 5029))
    for row in votes:
        if row["direction"] == "join":
            row["votes"]["pair"] = "undecided"
    assert scoring.paired_report(draw_data, votes)["status"] == "hold"
    for row in votes:
        row["votes"]["pair"] = "different" if row["direction"] == "join" else "same"
    assert scoring.paired_report(draw_data, votes)["status"] == "stop"


def test_upgrade_membership_includes_unlabeled_records_and_collapses_only_identical_references() -> None:
    base = {b: {str(i): str(i) for i in range(n)} for b, n in (("a", 4), ("b", 1001), ("c", 15001))}
    proposed = {b: ids | {"0": "1", "2": "1"} for b, ids in base.items()}
    reference = {b: ids | {"0": "1"} for b, ids in base.items()}
    renamed = {b: {sid: "v" + group for sid, group in ids.items()} for b, ids in reference.items()}

    def compare(reverse: dict[str, dict[str, str]]) -> dict[str, Any]:
        return upgrade._comparisons(
            {"candidate": proposed, "deployment": reference, "reverse": reverse},
            {b: {} for b in base},
            {b: set(ids) for b, ids in base.items()},
            {"seed": 41, "per_cell": 10},
        )

    data = compare(renamed)
    assert data["shared_reference"] and list(data["comparisons"]) == ["deployment"]
    # One undecided per two joins in every block. Treating them all as wrong is a sensitivity only.
    votes = [{**r, "votes": {"pair": "same" if i % 2 else "undecided"}} for i, r in enumerate(data["decisions"])]
    assert scoring.paired_report({**data, "study": "upgrade"}, votes)["status"] == "clear"
    renamed["c"].update({"0": "v0", "2": "v1"})
    assert not compare(renamed)["shared_reference"]  # Same counts, different members.
    renamed["c"]["3"] = "v4"
    distinct = compare(renamed)
    votes = [
        {**r, "votes": {"pair": "same" if r["direction"] == "join" else "undecided"}} for r in distinct["decisions"]
    ]
    result = scoring.paired_report({**distinct, "study": "upgrade"}, votes)
    # The reverse comparison has strong overall coverage but no decisive split.
    assert result["comparisons"]["deployment"]["outcome"] == "better"
    assert result["status"] == "hold"
    assert compare(proposed)["status"] == "stop"


@pytest.mark.parametrize("packet_inputs", ["dev_test"], indirect=True)
def test_upgrade_draw_requires_the_registered_full_reference_and_blind_seed(
    tmp_path: Path, packet_inputs: tuple[str, IdentityLedger]
) -> None:
    _, ledger = packet_inputs
    design = _json(tmp_path / "design.json", {"model_seed": 42, "per_cell": 5, "seed": 7})
    calibration = {
        **ledger.bindings,
        "role": "eps_cal",
        "linkage": {"large_merge_eps": 0.32, "large_merge_min_size": 20},
        "batching_threshold": 15000,
        "screen": False,
        "model_seed": 42,
        "model_manifest_sha256": "f" * 64,
        "metric": "log1p_author_unhappiness",
        "mixed_weight": 1.5,
        "selected_eps": 0.37,
    }
    new = tmp_path / "candidate.json"
    old = tmp_path / "reference.json"
    args = Namespace(study="upgrade", candidate=[new, tmp_path], incumbent=[old, tmp_path], design=design)
    _json(new, calibration)
    _json(old, {**calibration, "linkage": {}})
    with pytest.raises(ValueError):
        draw.draw(args, ledger)
    _json(old, calibration)
    _json(new, {**calibration, "model_seed": 101})
    with pytest.raises(ValueError):
        draw.draw(args, ledger)
    _json(new, {**calibration, "role": "final_test"})
    with pytest.raises(ValueError):
        draw.draw(args, ledger)


def test_pooled_reverse_match_is_bracketed_and_breaks_count_ties_by_deployment_then_eps() -> None:
    counts = {0.33: 109, 0.35: 101, 0.37: 99}
    assert upgrade._match(counts, 100, 0.37) == 0.37
    assert upgrade._match(counts, 100, 0.36) == 0.35
    with pytest.raises(ValueError):
        upgrade._match(counts, 98, 0.35)


@pytest.mark.parametrize("packet_inputs", ["dev_test"], indirect=True)
def test_paired_capture_uses_common_seeds_and_rejects_one_sided_attachments(
    packet_inputs: tuple[str, IdentityLedger], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from s2and._sha256 import sha256_file
    from scripts.judging.decision_capture import _SCHEMA

    block, ledger = packet_inputs
    design = _json(tmp_path / "design.json", {"max_shown": 5, "per_view": 10, "floor": 2, "seed": 42})

    def replay(arm: str, *, skip: bool = False, seeds: str = "same", target: list[int] | None = None) -> Path:
        root = tmp_path / arm
        (root / "attachments").mkdir(parents=True, exist_ok=True)

        def row(sid: int, view: str, target: list[int]) -> dict[str, Any]:
            members = [f"{s}-0" for s in target]
            return {
                "block": block,
                "query_signature_id": f"{sid}-0",
                "eps": 0.4,
                "query_view": view,
                "final_action": "link" if target else "abstain",
                "target_signature_ids": members,
                "target_seed_signature_ids": members[:1],
            }

        natural = [
            row(21, "full", [11] if arm == "candidate" else [13]),
            row(22, "full", []),
            row(23, "full", [14, 21] if arm == "candidate" else [14]),
        ]
        attachments = [] if skip else [row(24, "initial_only", target or [])]
        for folder, records in ((root, natural), (root / "attachments", attachments)):
            pq.write_table(pa.Table.from_pylist(records, schema=_SCHEMA), folder / "all.parquet")
        return _json(
            root / "replay.json",
            {
                **ledger.bindings,
                "model_manifest_sha256": arm,
                "eps": 0.4,
                "role": "dev_test",
                "orcid_hidden": True,
                "kind": "natural",
                "since": "a",
                "until": "b",
                "arrivals_sha256": "shared",
                "requests_per_block": 3,
                "batching_threshold": 5,
                "blocks": {
                    block: {
                        "path": "all.parquet",
                        "binding": {"request_sha256": "common"},
                        "queries": [r["query_signature_id"] for r in natural],
                        "sha256": sha256_file(root / "all.parquet"),
                        "seed_sha256": seeds,
                        "attachments_sha256": sha256_file(root / "attachments/all.parquet"),
                    }
                },
            },
        )

    args = Namespace(
        study="linker", role="dev_test", design=design, candidate=replay("candidate"), incumbent=replay("incumbent")
    )
    data = draw.draw(args, ledger)
    [switch] = data["decisions"]
    assert switch["direction"] == "switch" and len(study._items(0, switch)) == 2
    assert data["population"]["full"][block]["agreement"] == 2
    assert data["population"]["initial_only"][block]["agreement"] == 1
    # Omit the switch and one initial-only agreement. Only the lost switch limits the comparison.
    with monkeypatch.context() as context:
        context.setattr(draw, "_eligible", lambda view, query, members: query not in {"21-0", "24-0"})
        filtered = draw.draw(args, ledger)
        assert not filtered["decisions"]
        [warning] = filtered["warnings"]
        assert "full" in warning and "1/1" in warning and block not in warning
    replay("incumbent", skip=True)
    unmatched = draw.draw(args, ledger)
    assert unmatched["status"] == "hold" and unmatched["unpaired"][0]["only"] == "candidate"
    replay("incumbent", seeds="changed")
    with pytest.raises(ValueError):
        draw.draw(args, ledger)
    # Even a diagnostic comparison must respect the pairing if both inputs are replays.
    with pytest.raises(ValueError):
        paired_replays(ledger, "dev_test", args.candidate, args.incumbent, diagnostic=True)
    # Different original seeds and order, identical complete target.
    replay("candidate", target=[11, 13])
    replay("incumbent", target=[13, 11])
    paired = draw.draw(args, ledger)
    assert paired["decisions"] == data["decisions"]
    assert paired["population"]["initial_only"][block]["agreement"] == 1
    assert paired["population"]["initial_only"][block]["identical_target_disjoint_seeds"] == 1

    # Distinct complete targets remain a switch even if the sample shows only their common paper.
    replay("candidate", target=[11, 22])
    replay("incumbent", target=[13, 22])
    counts = draw.draw(args, ledger)["population"]["initial_only"][block]
    assert counts["switch"] == counts["partial_overlap_switch"] == 1
    _json(design, {"max_shown": 1, "per_view": 10, "floor": 2, "seed": 42})
    with pytest.raises(ValueError):
        draw.draw(args, ledger)


def test_gate_action_alone_is_stable_and_redraw_retains_only_identical_evidence(
    packet_inputs: tuple[str, IdentityLedger], tmp_path: Path
) -> None:
    from s2and._sha256 import sha256_file
    from scripts.common.stage0_invariants import PROVISIONAL_CUTOFFS_MARKER
    from scripts.judging.decision_capture import _SCHEMA

    block, ledger = packet_inputs
    model = tmp_path / "model"
    model.mkdir()
    sha = sha256_file(_json(model / "manifest.json", {}))
    marker = _json(model / PROVISIONAL_CUTOFFS_MARKER, {})
    design = _json(
        tmp_path / "design.json",
        {
            "max_shown": 1,
            "per_band": 2,
            "min_labels": 2,
            "min_blocks": 2,
            "min_band": 1,
            "seed": 7,
            "score_edges": [0.5],
        },
    )
    calibration = _json(
        tmp_path / "cal.json",
        {
            "model_manifest_sha256": sha,
            "role": "eps_cal",
            "screen": False,
            "selected_eps": 0.4,
            "curve": [{"eps": 0.4}, {"eps": 0.6}],
        },
    )

    def capture(kind: str, *, action: str = "link", score: float = 0.6, max_year: int = 2026) -> Path:
        view, sid = ("full", "21-0") if kind == "simulated" else ("initial_only", "22-0")
        data = [
            {
                "block": block,
                "query_signature_id": sid,
                "query_view": view,
                "eps": 0.4,
                "final_action": action,
                "candidate_signature_ids": ["11-0", "14-0"],
                "chosen_probability": score,
            }
        ]
        path = tmp_path / f"{kind}.parquet"
        pq.write_table(pa.Table.from_pylist(data, schema=_SCHEMA), path)
        return _json(
            tmp_path / f"{kind}.json",
            {
                **ledger.bindings,
                "role": "gate_thresh",
                "model_manifest_sha256": sha,
                "eps": 0.4,
                "batching_threshold": 5,
                "since": "start",
                "until": "end",
                "arrivals_sha256": "digest",
                "requests_per_block": 1,
                "recent_years": 1,
                "max_year": max_year,
                "orcid_hidden": True,
                "kind": kind,
                "calibration_sha256": sha256_file(calibration),
                "blocks": {
                    block: {
                        "queries": [sid],
                        "sha256": sha256_file(path),
                        "path": path.name,
                        "seed_sha256": "seeds",
                        "binding": {"request_sha256": "input"},
                    }
                },
            },
        )

    args = Namespace(
        study="cutoff",
        design=design,
        model_path=model,
        previous=None,
        calibration=calibration,
        natural=capture("natural"),
        simulated=capture("simulated"),
    )
    frame = draw.draw(args, ledger)
    protocol = _json(tmp_path / "protocol.json", {"families": ["A", "B"], "max_items": 50, "study_id": "cutoff"})
    verified = {study._evidence(row): {"choice": "same"} for row in frame["decisions"]}
    args.previous = _json(
        tmp_path / "ready.json",
        {
            **frame,
            "ledger": ledger.bindings,
            "status": "ready",
            "verified_votes": verified,
            "items_used": 14,
            "protocol_sha256": sha256_file(protocol),
        },
    )
    _json(marker, {"cutoff_study_sha256": sha256_file(args.previous)})
    capture("simulated", max_year=2025)
    with pytest.raises(ValueError):
        draw.draw(args, ledger)
    capture("simulated")
    capture("natural", action="abstain")
    assert draw.draw(args, ledger)["status"] == "stable"
    capture("natural", action="abstain", score=0.3)
    second = draw.draw(args, ledger)
    assert second["changed_views"] == ["initial_only"] and second["round"] == 2
    changed = second["decisions"][-1]
    assert study._evidence(changed) in verified
    assert study._evidence({**changed, "targets": {"choice": changed["shown"]["choice"]}}) not in verified
    package = Namespace(
        draw=_json(tmp_path / "draw.json", second),
        previous=args.previous,
        protocol=protocol,
        key=tmp_path / "key.json",
        output_dir=tmp_path / "blind",
        controls=None,
        orcid_cache=tmp_path / "cache",
    )
    counts = study.package(package, ledger)
    assert counts["carried_decisions"] == 2 and counts["new_items"] == 0
    _json(protocol, {"families": ["A", "C"], "max_items": 50, "study_id": "cutoff"})
    with pytest.raises(ValueError):
        study.package(package, ledger)


def test_jsonl_is_line_based_and_flags_surname_rotation_after_url_removal(tmp_path: Path) -> None:
    blocks = {1: "a smith", 2: "a lee"}
    row = {"item": 1, "verdict": "same", "confidence": "medium", "reason": "evidence\u2028here https://web.test/lee"}
    raw = json.dumps(row, ensure_ascii=False).encode()
    assert study.read_verdicts(raw, {1}, tmp_path, blocks=blocks) == {1: "same"}
    with pytest.raises(ValueError):
        study.read_verdicts(json.dumps({**row, "reason": "Lee is the author"}).encode(), {1}, tmp_path, blocks=blocks)


def test_votes_must_cover_each_requested_item_once(tmp_path: Path) -> None:
    answer = _votes(tmp_path / "votes.jsonl", {1: "same"}).read_bytes()
    for payload in (answer + answer, b""):
        with pytest.raises(ValueError):
            study.read_verdicts(payload, {1}, tmp_path, blocks={1: "a smith"})


def test_controls_check_hidden_members_and_namesake_provenance(
    tmp_path: Path, packet_inputs: tuple[str, IdentityLedger]
) -> None:
    block, ledger = packet_inputs
    gold = ledger.for_block(block).scored()
    first, second = gold["11-0"], gold["13-0"]
    assert first != second
    rng = Random(42)

    def check(pool: list[Question], *, same: int = 0, hard: int = 0, other: int = 0) -> list[Question]:
        quotas = {"same": same, "different_same_name": hard, "different": other}
        return controls.plant_controls(pool, quotas, ledger, tmp_path, rng)

    # A displayed unknown and a conflicting hidden member both disqualify a positive.
    with pytest.raises(ValueError):
        check(
            [
                Question(block, "11-0", ("14-0", "21-0"), ("14-0", "21-0"), "pool"),
                Question(block, "11-0", ("31-0", "13-0"), ("31-0",), "pool"),
            ],
            same=1,
        )
    negative = Question(block, "11-0", ("13-0",), ("13-0",), "pool")

    def person(key: str, identity: str, name: str) -> None:
        _json(
            tmp_path / f"{key}.json",
            {"status": 200, "person": {"path": f"/{identity}/person", "name": {"given-names": {"value": name}}}},
        )

    person(first, first, " Alex ")
    person(second, first, "A.")
    with pytest.raises(ValueError):
        check([negative], hard=1)
    person(second, second, "A.")
    assert check([negative], hard=1)[0].gold_verdict == "different"
    person(second, second, "alex")
    with pytest.raises(ValueError):
        check([negative], other=1)
