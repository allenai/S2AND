"""Release diagnostics, paired sampling and blind review with tiny local inputs."""

from __future__ import annotations

import json
from argparse import Namespace
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.common.identity_ledger import IdentityLedger
from scripts.common.release_evidence import paired_replays
from scripts.eps.changes import add_event_review, draw_changes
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


def _judged(rates: dict[float, float], *, per_score: int = 20) -> list[dict[str, Any]]:
    """Give each score the stated share of "same" answers, spread evenly over three blocks."""
    return [
        {"block": "abc"[i % 3], "score": score, "votes": {"choice": "same" if i < rate * per_score else "different"}}
        for score, rate in rates.items()
        for i in range(per_score)
    ]


def test_cutoff_fits_committed_answers_and_holds_without_a_supported_crossing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(scoring, "DRAWS", 50)
    design = {"seed": 5, "min_blocks": 2, "min_near": 30}
    rising = {0.5: 0.2, 0.6: 0.4, 0.7: 0.6, 0.8: 0.8, 0.9: 0.9, 0.95: 0.95}
    rows = _judged(rising)
    fit = scoring._cutoff(rows, design)
    assert 0.75 < fit["cutoff"] < 0.85 and fit["interval95"][0] <= fit["cutoff"] <= fit["interval95"][1]
    # Answers without a committed, unopposed judge never move the fit. Only the bounds use them.
    unknown = [{"block": "a", "score": 0.85, "votes": {"choice": v}} for v in ("undecided", "conflict") * 10]
    mixed = scoring._cutoff(rows + unknown, design)
    assert mixed["cutoff"] == fit["cutoff"] and (mixed["undecided"], mixed["conflict"]) == (10, 10)
    assert mixed["missing_bounds"]["all_same"] < fit["cutoff"] < mixed["missing_bounds"]["all_different"]
    for unsupported in (
        _judged({0.5: 1.0, 0.9: 1.0}),  # One class.
        _judged({0.5: 0.0, 0.9: 1.0}),  # Separated answers have no finite slope.
        _judged({0.5: 0.6, 0.9: 0.4}),  # Correctness falls with the score.
        _judged({0.5: 0.1, 0.6: 0.2, 0.7: 0.3}),  # The crossing lies above every judged score.
    ):
        assert scoring._cutoff(unsupported, design)["cutoff"] is None
    assert scoring._cutoff(rows, {**design, "min_near": 100})["cutoff"] is None
    assert scoring._cutoff([{**r, "block": "a"} for r in rows], design)["cutoff"] is None
    views = [{**r, "view": v} for v in scoring.VIEWS for r in rows]
    assert scoring.cutoff_report({"design": design}, views)["status"] == "ready"
    assert scoring.cutoff_report({"design": design}, views[: len(rows)])["status"] == "hold"


def test_one_committed_judge_labels_a_cutoff_answer_but_never_a_paired_one() -> None:
    assert study._outcome("same", "cannot_tell", True) == "same"
    assert study._outcome("same", "cannot_tell", False) == "undecided"
    assert study._outcome("same", "different", True) == "conflict"
    assert study._outcome("different", "different", False) == "different"
    assert study._outcome("cannot_tell", "cannot_tell", True) == "undecided"


def test_cutoff_controls_also_limit_each_judges_own_wrong_answers() -> None:
    records = {
        i: {"gold_verdict": gold, "stratum": stratum}
        for i, (gold, stratum) in enumerate(
            [("same", "control_same")] * 10
            + [("different", "control_different_same_name")] * 10
            + [(None, "full/1")] * 140
        )
    }
    right = {i: r["gold_verdict"] or "same" for i, r in records.items()}
    careless = {**right, 10: "same", 11: "same"}
    # Two wrong answers out of ten still satisfy the shared limits for paired studies.
    assert study._check_controls(records, [right, careless], False)["passed"]
    assert not study._check_controls(records, [right, careless], True)["passed"]
    assert study._check_controls(records, [right, right], True)["passed"]


def test_band_sample_records_inclusion_probability() -> None:
    design = {"seed": 42, "per_band": 2, "score_edges": [0.5], "max_shown": 1}
    report: dict[str, Any] = {"study": "cutoff", "cells": {}, "decisions": []}
    choices = [
        {**draw._decision("a ross", str(i), "full", {"choice": ["one", "two"]}, design), "stratum": "full/0"}
        for i in range(5)
    ]
    draw._sample(iter(choices), report, design)
    assert [r["inclusion_probability"] for r in report["decisions"]] == [0.4, 0.4]
    assert draw._allocate({"a": 80, "b": 4, "c": 1}, 15, 4) == {"a": 10, "b": 4, "c": 1}


def test_band_sample_weighted_per_block_cap_prevents_single_block_dominance() -> None:
    design = {"seed": 42, "per_band": 6, "max_per_block": 3, "score_edges": [0.5], "max_shown": 1}
    report: dict[str, Any] = {"study": "cutoff", "cells": {}, "decisions": []}
    choices = (
        [
            {**draw._decision("s joshi", f"j{i}", "full", {"choice": ["one"]}, design), "stratum": "full/0"}
            for i in range(100)
        ]
        + [
            {**draw._decision("b small", f"b{i}", "full", {"choice": ["one"]}, design), "stratum": "full/0"}
            for i in range(4)
        ]
        + [
            {**draw._decision("c tiny", f"c{i}", "full", {"choice": ["one"]}, design), "stratum": "full/0"}
            for i in range(2)
        ]
    )
    draw._sample(iter(choices), report, design)
    by_block = Counter(r["block"] for r in report["decisions"])
    assert sum(by_block.values()) == 6
    assert all(count <= 3 for count in by_block.values())
    # Exact Horvitz-Thompson expansion inside every represented block.
    assert sum(1 / r["inclusion_probability"] for r in report["decisions"] if r["block"] == "s joshi") == pytest.approx(
        100.0
    )
    assert sum(1 / r["inclusion_probability"] for r in report["decisions"] if r["block"] == "b small") == pytest.approx(
        4.0
    )
    assert sum(1 / r["inclusion_probability"] for r in report["decisions"] if r["block"] == "c tiny") == pytest.approx(
        2.0
    )


@pytest.mark.parametrize("packet_inputs", ["dev_test"], indirect=True)
def test_marginal_review_preserves_multipaper_controls(
    tmp_path: Path, packet_inputs: tuple[str, IdentityLedger]
) -> None:
    block, ledger = packet_inputs
    gold = ledger.for_block(block).scored()
    prior = {**dict.fromkeys(gold, "first"), **dict.fromkeys(["21-0", "22-0", "23-0", "24-0"], "second")}
    candidate = {block: dict.fromkeys(prior, "merged")}
    eligible = {block: set(prior)}
    data = draw_changes(
        candidate, {block: prior}, {block: gold}, eligible, seed=42, per_cell=12, event_reviews=["join"]
    )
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
    )
    with pytest.raises(ValueError):
        study.package(args, ledger)
    assert not args.output_dir.exists() and not args.key.exists()
    rows = pq.read_table(pool).to_pylist()
    rows[1]["target_signature_ids"].append("11-0")
    pq.write_table(pa.Table.from_pylist(rows), pool)
    study.package(args, ledger)
    items = json.loads(args.key.read_bytes())["items"].values()
    # The sample is mostly pairs, so one control shows one paper. The fragment needs one with three.
    assert sorted(len(q["shown_group_signature_ids"]) for q in items if q["gold_verdict"]) == [1, 3]


def test_controls_offer_each_sampled_display_size_up_to_the_target(tmp_path: Path) -> None:
    pool = tmp_path / "pool.parquet"
    rows = [(f"q{i}", [f"t{i}-{j}" for j in range(n)]) for i, n in enumerate((1, 5))]
    pq.write_table(
        pa.Table.from_pylist(
            [{"block": "a smith", "query_signature_id": q, "target_signature_ids": t} for q, t in rows]
        ),
        pool,
    )

    def displays(sizes: list[int]) -> list[tuple[str, int]]:
        items = controls.read_controls(pool, {"a smith"}, set(), Random(0), sizes)
        return sorted((item.query_signature_id, len(item.shown_group_signature_ids)) for item in items)

    assert displays([1, 1, 1]) == [("q0", 1), ("q1", 1)]
    assert displays([1, 4, 1]) == [("q0", 1), ("q1", 1), ("q1", 4)]


def test_control_order_follows_sample_affiliations_and_falls_back_when_short() -> None:
    natural = [(1, True)] + [(1, False)] * 3

    def ranked(candidates: list[tuple[bool, bool]]) -> list[tuple[bool, bool]]:
        pool = [Question("a smith", f"q{i}", (f"t{i}",), (f"t{i}",), "pool") for i in range(len(candidates))]
        same = {item: person for item, (person, _) in zip(pool, candidates, strict=True)}
        cells = {item: (1, affiliated) for item, (_, affiliated) in zip(pool, candidates, strict=True)}
        return [(same[item], cells[item][1]) for item in controls._matched_order(pool, same, cells, natural)]

    # Each answer takes one affiliated query for every three bare ones, as the sample does.
    order = ranked([(person, affiliated) for person in (True, False) for affiliated in (True, False) for _ in range(4)])
    for person in (True, False):
        assert sorted([affiliated for p, affiliated in order if p is person][:4]) == [False, False, False, True]
    # Too few bare queries: affiliated ones fill the rest.
    assert ranked([(True, True)] * 3 + [(True, False)]) == [(True, False)] + [(True, True)] * 3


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
    # The builder supplies both control inputs from the role's own Gold groups and bylines.
    built = tmp_path / "controls"
    assert controls.build(ledger, data["role"], built)["identities"] == len(set(gold.values()))
    # These bylines carry only the shared initial. Spell out one name so ordinary negatives exist.
    record = built / "orcid-cache" / f"{gold['13-0']}.json"
    _json(record, json.loads(record.read_bytes()) | {"person": {"name": {"given-names": {"value": "Gerd"}}}})
    protocol = _json(tmp_path / "protocol.json", {"study_id": "dev", "families": ["first", "other"], "max_items": 100})
    args = Namespace(
        draw=path,
        protocol=protocol,
        orcid_cache=built / "orcid-cache",
        controls=built / "controls.parquet",
        output_dir=tmp_path / "blind",
        key=tmp_path / "key.json",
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
    assert counts["new_items"] == len(data["decisions"])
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


def test_event_review_draws_each_piece_once_against_the_largest_piece(tmp_path: Path) -> None:
    # The candidate joins a pair with four single mentions. One of the four is not eligible.
    prior = {"b": {"1": "a", "2": "b", "3": "c", "4": "c", "5": "d", "6": "e"}}
    new = {"b": dict.fromkeys(prior["b"], "z")}
    eligible = {"b": set(prior["b"]) - {"6"}}
    data = draw_changes(new, prior, {"b": {}}, eligible, seed=123)
    original = len(data["decisions"])
    add_event_review(data, "join", new, prior, eligible)
    panel = study._draw(_json(tmp_path / "sample.json", data))
    review = panel["marginal_merges"]
    # Five pieces give four events, never the ten pairs of pieces.
    assert review["eligible"] == 3 and review["excluded"] == 1
    events = [panel["decisions"][event["decision"]] for event in review["events"]]
    assert {event["query_signature_id"] for event in events} == {"1", "2", "5"}
    assert all(sorted(event["targets"]["pair"]) == ["3", "4"] for event in events)
    assert len(panel["decisions"]) == original + 3

    # Between single mentions an event is the same blind question as an ordinary pair. Ask it once.
    singles = {"b": {"1": "a", "2": "b", "3": "c"}}
    shared = draw_changes(
        {"b": dict.fromkeys("123", "z")}, singles, {"b": {}}, {"b": set("123")}, seed=123, event_reviews=["join"]
    )
    assert len(shared["decisions"]) == 3
    assert len({event["decision"] for event in shared["marginal_merges"]["events"]}) == 2
    rows = [{**r, "votes": {"pair": "same"}, "committed": {"pair": "same"}} for r in shared["decisions"]]
    shared_report = scoring.paired_report(shared, rows)
    assert shared_report["missing_gold"]["overall"]["drawn"] == 3
    assert shared_report["event_review"]["directions"] == ["marginal_merges"]
    assert shared_report["event_review"]["drawn"] == 2

    # A band with more events than its quota is sampled. With the arms swapped the events are candidate splits.
    whole = {"g": dict.fromkeys(map(str, range(1001)), "p")}
    cut = {"g": {sid: sid if int(sid) < 45 else "rest" for sid in whole["g"]}}
    mirror = draw_changes(cut, whole, {"g": {}}, {"g": set(whole["g"])}, seed=123, event_reviews=["split"])
    assert "marginal_merges" not in mirror
    assert mirror["marginal_splits"]["bands"]["1001-15000"] == {
        "eligible": 45,
        "drawn": 40,
        "inclusion_probability": 40 / 45,
    }


def test_event_review_needs_decided_events_across_blocks() -> None:
    def check(verdicts: list[str], blocks: list[int] | None = None) -> dict[str, Any]:
        blocks = blocks or [i % 10 for i in range(len(verdicts))]
        # Shuffled verdicts give the blocks different mixes, so the block bootstrap has spread.
        verdicts = Random(0).sample(verdicts, len(verdicts))
        rows = [{"block": str(b), "committed": {"pair": v}} for b, v in zip(blocks, verdicts, strict=True)]
        design = {
            "eligible": 5000,
            "by_block": dict.fromkeys(map(str, range(10)), 500),
            "bands": {"all": {"eligible": 5000, "drawn": len(rows), "inclusion_probability": len(rows) / 5000}},
            "events": [{"decision": i, "band": "all"} for i in range(len(rows))],
        }
        return scoring._event_review("marginal_merges", design, rows, 42)

    review = check(["different"] * 30 + ["same"] * 90)
    assert review["supported"] and review["wrong_rate"] == pytest.approx(0.25)
    assert review["interval95"][0] < 0.25 < review["interval95"][1] and "passed" not in review
    # Opposed judges and a majority of undecided events leave the direction inconclusive, whatever the rest say.
    thin = check(["same"] * 50 + ["conflict"] * 70)
    assert thin["wrong_rate"] == 0 and not thin["supported"] and thin["interval95"] is None
    assert not check(["same"] * 120, blocks=[0] * 120)["supported"]
    # A direction in which the candidate changed nothing has nothing to judge.
    assert check([])["supported"]


def test_event_review_weights_each_band_by_its_events() -> None:
    # The censused small band holds 40 of 4,040 events. Half of it is wrong.
    verdicts = ["different"] * 20 + ["same"] * 60
    rows = [
        {"block": "small" if i < 40 else f"giant{i % 4}", "committed": {"pair": verdict}}
        for i, verdict in enumerate(verdicts)
    ]
    design = {
        "eligible": 4040,
        "by_block": {"small": 40, **{f"giant{i}": 1000 for i in range(4)}},
        "bands": {
            "<=1000": {"eligible": 40, "drawn": 40, "inclusion_probability": 1.0},
            ">15000": {"eligible": 4000, "drawn": 40, "inclusion_probability": 0.01},
        },
        "events": [{"decision": i, "band": "<=1000" if i < 40 else ">15000"} for i in range(80)],
    }
    review = scoring._event_review("marginal_merges", design, rows, 42)
    assert review["bands"]["<=1000"]["wrong_rate"] == 0.5
    assert review["wrong_rate"] == pytest.approx(20 / 4040)


def _net_events(merges: list[str], splits: list[str]) -> dict[str, Any]:
    """Score both event directions, each shuffled over ten blocks with 5,000 eligible events."""
    draw: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for name, verdicts in (("marginal_merges", merges), ("marginal_splits", splits)):
        n = 5000 if verdicts else 0
        draw[name] = {
            "eligible": n,
            "by_block": dict.fromkeys(map(str, range(10)), n // 10) if n else {},
            "bands": {
                "all": {
                    "eligible": n,
                    "drawn": len(verdicts),
                    "inclusion_probability": len(verdicts) / n if n else None,
                }
            },
            "events": [{"decision": len(rows) + i, "band": "all"} for i in range(len(verdicts))],
        }
        shuffled = Random(len(rows)).sample(verdicts, len(verdicts))
        rows += [{"block": str(i % 10), "committed": {"pair": v}} for i, v in enumerate(shuffled)]
    reviews = {name: scoring._event_review(name, draw[name], rows, 42) for name in draw}
    return scoring._net_event_cost(draw, rows, reviews, 42)


def test_event_review_gates_on_the_paired_net_cost_of_both_directions() -> None:
    # 40% of candidate joins are wrong, but its splits undo 80% wrong incumbent joins. Under the 2:1 cost
    # the joins add 2 x 48 - 72 = 24 and the splits save 192 - 24 = 168 per 120 events.
    better = _net_events(["different"] * 48 + ["same"] * 72, ["same"] * 24 + ["different"] * 96)
    assert better["delta_per_100"] == pytest.approx(-60) and better["net_cost_delta"] == pytest.approx(-6000)
    assert better["supported"] and better["outcome"] == "better" and better["passed"]
    assert better["bands"]["all"] == {
        "eligible": 10000,
        "drawn": 240,
        "decisive": 240,
        "delta_per_100": pytest.approx(-60),
    }
    # Mostly wrong joins and wrong splits are worse than the incumbent's choices.
    worse = _net_events(["different"] * 90 + ["same"] * 30, ["same"] * 90 + ["different"] * 30)
    assert worse["interval95"][0] > 0 and worse["outcome"] == "worse" and not worse["passed"]
    # A balanced result is unresolved and does not hold.
    tie = _net_events(["different"] * 40 + ["same"] * 80, ["same"] * 40 + ["different"] * 20)
    assert tie["interval95"][0] < 0 < tie["interval95"][1] and tie["outcome"] == "unresolved" and tie["passed"]
    # Undecided events count at half cost in the primary estimate and drop out of the decided-only one.
    undecided = _net_events(["same"] * 100 + ["undecided"] * 20, ["same"] * 60 + ["different"] * 60)
    assert undecided["estimates"]["primary"]["delta_per_100"] == pytest.approx(100 * (-100 + 10 - 60) / 240)
    assert undecided["estimates"]["excluded"]["delta_per_100"] == pytest.approx(100 * (-100 - 60) / 220)
    # Either direction without decisive support leaves the whole review inconclusive.
    thin = _net_events(["same"] * 120, ["same"] * 20 + ["undecided"] * 100)
    assert not thin["supported"] and thin["interval95"] is None and not thin["passed"]
    # A direction without events needs no support. With no events at all there is nothing to judge.
    one_way = _net_events(["same"] * 120, [])
    assert one_way["supported"] and one_way["outcome"] == "better" and one_way["drawn"] == 120
    empty = _net_events([], [])
    assert empty["supported"] and empty["passed"] and empty["outcome"] == "parity"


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

    def replay(
        arm: str, *, skip: bool = False, seeds: str = "same", target: list[int] | None = None, **extra: Any
    ) -> Path:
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
                **extra,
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
    # A development replay at a borrowed EPS or with unreviewed cutoffs stays a diagnostic.
    for extra in ({"calibration_sha256": "sweep"}, {"provisional_cutoffs": True}):
        replay("candidate", **extra)
        paired_replays(ledger, "dev_test", args.candidate, args.incumbent, diagnostic=True)
        with pytest.raises(ValueError):
            draw.draw(args, ledger)
    replay("candidate")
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


def test_cutoff_draw_follows_the_sweep_and_can_take_both_views_from_the_simulation(
    packet_inputs: tuple[str, IdentityLedger], tmp_path: Path
) -> None:
    from s2and._sha256 import sha256_file
    from scripts.judging.decision_capture import _SCHEMA

    block, ledger = packet_inputs
    model = tmp_path / "model"
    model.mkdir()
    sha = sha256_file(_json(model / "manifest.json", {}))
    design = _json(
        tmp_path / "design.json",
        {"max_shown": 1, "per_band": 2, "min_near": 1, "min_blocks": 2, "seed": 7, "score_edges": [0.5]},
    )
    selection = {
        "model_manifest_sha256": sha,
        "role": "eps_cal",
        "screen": False,
        "selected_eps": 0.4,
        "curve": [{"eps": 0.4}, {"eps": 0.6}],
    }
    calibration = _json(tmp_path / "cal.json", selection)

    def capture(kind: str, queries: dict[str, str]) -> Path:
        data = [
            {
                "block": block,
                "query_signature_id": sid,
                "query_view": view,
                "eps": 0.4,
                "final_action": "link",
                "candidate_signature_ids": ["11-0", "14-0"],
                "chosen_probability": 0.6,
            }
            for sid, view in queries.items()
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
                "recent_years": 1,
                "max_year": 2026,
                "orcid_hidden": True,
                "kind": kind,
                "calibration_sha256": sha256_file(calibration),
                "blocks": {block: {"queries": sorted(queries), "sha256": sha256_file(path), "path": path.name}},
            },
        )

    args = Namespace(
        study="cutoff",
        design=design,
        model_path=model,
        calibration=calibration,
        natural=capture("natural", {"22-0": "initial_only"}),
        simulated=capture("simulated", {"21-0": "full", "22-0": "initial_only"}),
    )
    frame = draw.draw(args, ledger)
    assert frame["initial_only_source"] == "natural"
    assert sorted(row["view"] for row in frame["decisions"]) == ["full", "initial_only"]
    simulated_only = draw.draw(Namespace(**(vars(args) | {"natural": None})), ledger)
    assert simulated_only["initial_only_source"] == "simulated"
    assert sorted(row["view"] for row in simulated_only["decisions"]) == ["full", "initial_only"]
    _json(calibration, {**selection, "selected_eps": 0.6})
    with pytest.raises(ValueError):
        draw.draw(args, ledger)


def test_jsonl_is_line_based_and_flags_surname_rotation_after_url_removal(tmp_path: Path) -> None:
    blocks = {1: "a smith", 2: "a lee", 3: "m rodriguesdeoliveira", 4: "j oliveira", 5: "j mathe", 6: "k sit"}
    row = {"item": 1, "verdict": "same", "confidence": "medium", "reason": "evidence\u2028here https://web.test/lee"}
    raw = json.dumps(row, ensure_ascii=False).encode()
    assert study.read_verdicts(raw, {1}, tmp_path, blocks=blocks) == {1: "same"}
    for item, reason in (
        (3, "Oliveira: same dental clinic"),
        (3, "Rodrigues de Oliveira: same lab"),
        (5, "Mathé: same hospital and Lee coauthor"),
    ):
        payload = json.dumps({**row, "item": item, "reason": reason}, ensure_ascii=False).encode()
        assert study.read_verdicts(payload, {item}, tmp_path, blocks=blocks) == {item: "same"}
    with pytest.raises(ValueError):
        study.read_verdicts(json.dumps({**row, "reason": "Lee is the author"}).encode(), {1}, tmp_path, blocks=blocks)
    with pytest.raises(ValueError):
        study.read_verdicts(
            json.dumps({**row, "item": 3, "reason": "Smith is the author"}).encode(), {3}, tmp_path, blocks=blocks
        )
    # A short surname inside a longer word does not count as naming it.
    with pytest.raises(ValueError):
        study.read_verdicts(
            json.dumps({**row, "item": 6, "reason": "Lee at the same university"}).encode(),
            {6},
            tmp_path,
            blocks=blocks,
        )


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
    # Two displays of one question count once.
    pair = Question(block, "11-0", ("14-0", "31-0"), ("14-0",), "pool")
    assert check([pair], same=1)
    with pytest.raises(ValueError):
        check([pair, replace(pair, shown_group_signature_ids=("31-0",))], same=2)
