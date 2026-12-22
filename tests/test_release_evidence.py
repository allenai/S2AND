"""Exercise the boundaries between old labels, new reviews and untouched holdouts."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from s2and._sha256 import sha256_file
from scripts.common.block_roles import ROLE_SHA256_FIELD, load_block_roles
from scripts.common.bundle_hashes import SHIPPED_MANIFEST_SHA256
from scripts.common.identity_ledger import EVIDENCE_SHA256_FIELD, load_identity_ledger
from scripts.common.release_evidence import require_clear
from scripts.eps.changes import GOLD_SPLIT_LIMIT, mandatory_profiles
from scripts.eps.compare_assignments import _incremental_comparison, _severe_career_breaks
from scripts.intake.assign_block_roles import BlockSpec, _holdout_exclusions, freeze_identity_roles
from scripts.judging.archive import Example, bank_examples, lookup, pilot_examples, study_sources
from scripts.release.decision import decide
from tests.stage0_world import build_stage0_world

pytestmark = pytest.mark.tooling


def test_exposure_guard_preserves_development_and_separates_promotion(tmp_path: Path) -> None:
    names = {
        "a khan": {"dev"},
        "a used": {"past"},
        "b used": {"past"},
        "c previous": {"0000-0002-1694-233X"},
        "d shared": {"dev"},
        "e promotion": {"reserved"},
        "f other": {"reserved"},
        "g clean": {"fresh"},
    }
    blocks = [BlockSpec(k, 2, source_split="development" if k == "a khan" else "holdout") for k in names]
    inventory = tmp_path / "history.json"
    sources = {"pilot": {"blocks": ["A_USED", "a khan"], "orcids": ["0000-0002-1694-233X"]}}
    inventory.write_text(json.dumps({"sources": sources, "promotion_blocks": ["e promotion"]}))
    assert _holdout_exclusions(inventory, blocks, names) == {
        "a used": "previously_examined",
        "b used": "exposed_identity",
        "c previous": "exposed_identity",
        "d shared": "exposed_identity",
        "e promotion": "reserved_promotion",
        "f other": "promotion_identity",
    }
    inventory.write_text(json.dumps({"sources": sources, "promotion_blocks": ["b used"]}))
    with pytest.raises(ValueError):
        _holdout_exclusions(inventory, blocks, names)


def test_anchor_identity_is_reserved_even_if_its_original_block_is_absent(tmp_path: Path) -> None:
    world = build_stage0_world(tmp_path)
    inventory = tmp_path / "history.json"
    sources = {"anchor_v1_dev_eval": {"blocks": ["z absent"], "orcids": ["0000-0002-1694-233X"]}}
    inventory.write_text(json.dumps({"sources": sources, "promotion_blocks": []}))
    freeze_input = world.evidence_path.parent / "freeze.parquet"
    roles = freeze_identity_roles(freeze_input, world.evidence_path, {"fit_pool": 3}, holdout_exclusions=inventory)
    assert roles["roles"]["fit_pool"] == ["c lane"]
    with pytest.raises(ValueError):
        freeze_identity_roles(
            freeze_input,
            world.evidence_path,
            {"gate_thresh": 1},
            holdout_exclusions=inventory,
            extra_pins={"a ross": "gate_thresh"},
        )


def test_archive_excludes_unmarked_reverse_controls_groups_training_and_conflicts(tmp_path: Path) -> None:
    package = "2026-12-05-eval26-unlabeled-test"
    base = {
        "block": "a ross",
        "package": package,
        "stratum": "ordinary",
        "control": False,
        "judge": "sol",
        "verdict": "same",
    }
    rows = []
    index = {}
    for i, (a, b) in enumerate([("a", "b"), ("c", "d"), ("d", "c"), ("e", "f"), ("g", "h"), ("i", "j")], 1):
        row = {
            **base,
            "pair_id": a + b,
            "query_signature_id": a,
            "shown_group_signature_ids": [b],
            "target_signature_ids": [b, "other"] if i == 4 else [b],
            "item": i,
            "stratum": "ctrl_diff" if i == 3 else "ordinary",
        }
        rows.append(row)
        index[f"{package}::{i}"] = {
            "item": i,
            "shard": package,
            "stratum": row["stratum"],
            "gold": "different" if i == 3 else None,
        }
    rows.extend(
        [
            {**rows[0], "judge": "astra"},
            {**rows[4], "judge": "astra", "verdict": "different"},
            {**rows[5], "judge": "astra", "package": "fit-train-non-orcid-1"},
        ]
    )
    panel = tmp_path / "panel1/private"
    panel.mkdir(parents=True)
    (panel / "item_meta.json").write_text(json.dumps(index))
    (tmp_path / "manifest.json").write_text(json.dumps({"judgments": len(rows), "pairs": len(index)}))
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "judgments.parquet")
    examples, _ = bank_examples(tmp_path, tmp_path)
    assert examples == [Example("a ross", "a", "b", "same", "sol_astra")]


def test_historical_pilot_exception_is_limited_to_original_cascade(tmp_path: Path) -> None:
    path = tmp_path / "pilot.parquet"
    row = {
        "block": "a ross",
        "sid_a": "a",
        "sid_b": "b",
        "n_orcid_endpoints": None,
        "final_verdict": "same",
        "label_source": "pilot50_cascade",
    }
    pq.write_table(pa.Table.from_pylist([row]), path)
    assert len(pilot_examples(path)) == 1
    pq.write_table(pa.Table.from_pylist([{**row, "label_source": "new"}]), path)
    with pytest.raises(ValueError):
        pilot_examples(path)


def test_archive_reads_one_file_per_block_and_the_label_store_map_by_study(tmp_path: Path) -> None:
    index = {
        "A Ross": "anchors/shared.arrow",
        "b crane": {"v483": "anchors/old.arrow", "anchor_v1": "anchors/new.arrow"},
    }
    assert study_sources(index, tmp_path, "v483") == {
        "a ross": tmp_path / "anchors/shared.arrow",
        "b crane": tmp_path / "anchors/old.arrow",
    }
    assert study_sources(index, tmp_path, "pilot100") == {"a ross": tmp_path / "anchors/shared.arrow"}


def test_archive_reattaches_only_dev_slots_and_names_the_original_error(tmp_path: Path) -> None:
    world = build_stage0_world(tmp_path)
    roles = freeze_identity_roles(
        world.evidence_path.parent / "freeze.parquet",
        world.evidence_path,
        {"dev_test": 1},
        extra_pins={"a ross": "dev_test"},
    )
    path = tmp_path / "dev-roles.json"
    path.write_text(json.dumps(roles))
    ledger = load_identity_ledger(world.evidence_path, load_block_roles(path))
    current = world.inputs["a ross"].arrow_dir / "signatures.arrow"
    old = tmp_path / "old.arrow"
    with pa.ipc.open_file(current) as reader:
        table = reader.read_all()
    old_names = [f"old-{x}" for x in table["signature_id"].to_pylist()]
    table = table.set_column(table.schema.get_field_index("signature_id"), "signature_id", pa.array(old_names))
    with pa.ipc.new_file(old, table.schema) as writer:
        writer.write_table(table)

    def row(a: int, b: int, verdict: str) -> Example:
        return Example("a ross", f"old-{a}-0", f"old-{b}-0", verdict, "other")

    examples = [
        row(10, 11, "same"),
        row(11, 10, "same"),
        row(12, 13, "different"),
        row(10, 14, "different"),
        row(11, 13, "same"),
        Example("z outside", "a", "b", "same", "other"),
    ]
    new = {f"{k}-0": str(v) for k, v in zip(range(10, 15), [1, 1, 2, 3, 1], strict=True)}
    old_ids = {f"{k}-0": str(v) for k, v in zip(range(10, 15), [1, 2, 2, 2, 3], strict=True)}
    report = lookup(examples, ledger, {"a ross": old}, {"a ross": new}, {"a ross": old_ids})
    assert report["exclusions"] == {"duplicate": 1, "outside_dev": 1}
    assert {row["outcome"] for row in report["alerts"]} == {
        "fixed_join",
        "fixed_split",
        "introduced_join",
        "introduced_split",
    }
    assert not lookup(examples[-1:], ledger, {}, {"a ross": new}, {"a ross": old_ids})["measured"]


WriteRecord = Callable[[str, dict], Path]
REFS = {ROLE_SHA256_FIELD: "roles", EVIDENCE_SHA256_FIELD: "ledger"}


@pytest.fixture
def write(tmp_path: Path) -> WriteRecord:
    def save(name: str, data: dict) -> Path:
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(data), encoding="utf8")
        return path

    return save


def _comparison(role: str) -> dict[str, Any]:
    return {
        **REFS,
        "role": role,
        "arms": {
            "candidate": {"model_manifest_sha256": "model"},
            "incumbent": {"model_manifest_sha256": SHIPPED_MANIFEST_SHA256},
        },
    }


def _card(role: str, delta: float, interval: list[float]) -> dict[str, Any]:
    return {
        **_comparison(role),
        "batching_threshold": 15000,
        "unmeasured_bands": [],
        "count_reviews": [],
        "paired": {"scopes": {"pooled": {"delta_u_pts": delta, "ci95_pts": interval}}},
        "improvement_established": interval[1] < 0,
        "large_joins": [],
        "snowball_splits": [],
        "snowball_merges": [],
        "large_splits": [],
        "join_profiles": [],
        "split_profiles": [],
        "card_failures": [],
    }


def _profile(name: str, new_pairs: int, gold_harm_pairs: int = 0, **fields: Any) -> dict[str, Any]:
    return {
        "block": "a block",
        "profile": name,
        "new_pairs": new_pairs,
        "gold_harm_pairs": gold_harm_pairs,
        "unlisted_pairs": 0,
        "events": [],
        **fields,
    }


def test_mandatory_profile_reviews_are_gold_spikes_and_the_largest(write: WriteRecord) -> None:
    # Twelve joins and splits. Join 11 is the smallest but joins 100 different-Gold pairs; join 10 only 99.
    joins = [_profile(f"j{i}", 9000 - 100 * i, 99 if i == 10 else 0) for i in range(11)]
    joins.append(_profile("j11", 200, gold_harm_pairs=100))
    # Ties on new pairs fall back to the profile ID, so split 9 beats splits 10 and 11.
    splits = [_profile(f"s{i:02}", 9000 - 100 * min(i, 9)) for i in range(12)]
    assert mandatory_profiles(joins, joins=True) == [*range(10), 11]
    assert mandatory_profiles(splits, joins=False) == list(range(10))
    assert mandatory_profiles(list(reversed(splits)), joins=False) == list(range(2, 12))
    # Split-side Gold spike rule: >= GOLD_SPLIT_LIMIT same-Gold pairs is mandatory even below top-10 size.
    splits_with_gold = [
        *splits,
        _profile("s_below", 150, gold_harm_pairs=GOLD_SPLIT_LIMIT - 1),
        _profile("s_spike", 100, gold_harm_pairs=GOLD_SPLIT_LIMIT),
    ]
    assert mandatory_profiles(splits_with_gold, joins=False) == [*range(10), 13]

    draw = write("sample", {**_comparison("dev_test"), "study": "clustering"})
    key = sha256_file(draw)
    card = write(
        "card",
        {
            **_card("dev_test", -0.3, [-0.5, -0.1]),
            "blind_draw_sha256": key,
            "join_profiles": joins,
            "split_profiles": splits,
        },
    )
    result = write("score", {"role": "dev_test", "study": "clustering", "draw_sha256": key, "status": "diagnostic"})
    archive = write(
        "archive", {"draw_sha256": key, **{s: {"measured": True, "changed": 0} for s in ("bank", "pilot100")}}
    )
    required = sorted([f"join_profiles/{i}" for i in (*range(10), 11)] + [f"split_profiles/{i}" for i in range(10)])

    def evaluate(**extra: str) -> dict:
        cases = {key: {"verdict": "supported", "evidence": "whole profile"} for key in required}
        cases.update({key: {"verdict": verdict, "evidence": "whole profile"} for key, verdict in extra.items()})
        review = write("review", {"card_sha256": sha256_file(card), "cases": cases})
        return decide(card, draw, result=result, archive=archive, review=review)

    pending = decide(card, draw, result=result, archive=archive, review=None)
    assert pending["status"] == "HOLD" and pending["required_cases"] == required
    assert (pending["flagged_profiles"], pending["mandatory_profiles"]) == (24, 21)
    clear = evaluate()
    assert clear["status"] == "CLEAR" and clear["reviewed_profiles"] == 21
    # A finding on a profile outside the mandatory set still counts.
    assert evaluate(**{"join_profiles/10": "harmful"})["status"] == "STOP"
    held = evaluate(**{"split_profiles/11": "unresolved"})
    assert held["status"] == "HOLD" and held["reviewed_profiles"] == 22
    with pytest.raises(ValueError, match="Unknown review case"):
        evaluate(**{"split_profiles/12": "supported"})


def test_severe_career_breaks_uses_exact_30_pt_boundary_symmetrically() -> None:
    block = "a muller"
    # Author A (20 mentions): incumbent main share 14/20 (70%) -> candidate 8/20 (40%), exact 30-pt drop (created).
    # Author B (20 mentions): incumbent 14/20 -> candidate 9/20 (25-pt drop, below threshold).
    # Author C (50 mentions): incumbent 20/50 (40%) -> candidate 35/50 (70%), exact 30-pt recovery (repaired, >=50).
    # Author D (19 mentions): below 20-mention floor, ignored even on a 50-pt drop.
    gold = {
        block: {
            **{f"a{i}": "oA" for i in range(20)},
            **{f"b{i}": "oB" for i in range(20)},
            **{f"c{i}": "oC" for i in range(50)},
            **{f"d{i}": "oD" for i in range(19)},
        }
    }
    incumbent = {
        block: {
            **{f"a{i}": "c1" if i < 14 else f"a_tail_{i}" for i in range(20)},
            **{f"b{i}": "c2" if i < 14 else f"b_tail_{i}" for i in range(20)},
            **{f"c{i}": "c3" if i < 20 else f"c_tail_{i}" for i in range(50)},
            **{f"d{i}": "c4" for i in range(19)},
        }
    }
    candidate = {
        block: {
            **{f"a{i}": "c1" if i < 8 else f"a_split_{i}" for i in range(20)},
            **{f"b{i}": "c2" if i < 9 else f"b_split_{i}" for i in range(20)},
            **{f"c{i}": "c3" if i < 35 else f"c_tail_{i}" for i in range(50)},
            **{f"d{i}": f"d_split_{i}" for i in range(19)},
        }
    }
    summary = _severe_career_breaks(candidate, incumbent, gold)
    assert summary["sizeable_authors"] == 3
    assert (summary["created"], summary["repaired"]) == (1, 1)
    assert (summary["created_ge50"], summary["repaired_ge50"]) == (0, 1)
    assert len(summary["top_created"]) == 1 and summary["top_created"][0]["mentions"] == 20


def test_incremental_comparison_flags_large_full_name_link_rate_or_recall_drops() -> None:
    inc = {
        "overall": {
            "queries": 100,
            "linked": 76,
            "new_profile": 24,
            "link_rate": 0.76,
            "gold_linkable": 50,
            "gold_recall": 0.96,
            "gold_false_links": 1,
        },
        "full": {
            "queries": 80,
            "linked": 64,
            "new_profile": 16,
            "link_rate": 0.80,
            "gold_linkable": 40,
            "gold_recall": 0.95,
            "gold_false_links": 1,
        },
    }
    cand = {
        "overall": {
            "queries": 100,
            "linked": 64,
            "new_profile": 36,
            "link_rate": 0.64,
            "gold_linkable": 50,
            "gold_recall": 0.90,
            "gold_false_links": 1,
        },
        "full": {
            "queries": 80,
            "linked": 52,
            "new_profile": 28,
            "link_rate": 0.65,
            "gold_linkable": 40,
            "gold_recall": 0.90,
            "gold_false_links": 1,
        },
    }
    comp = _incremental_comparison(cand, inc)
    assert comp["views"]["full"]["delta_link_rate_pts"] == pytest.approx(-15.0)
    assert comp["views"]["full"]["new_profile_change_pct"] == pytest.approx(75.0)
    assert comp["views"]["full"]["delta_gold_recall_pts"] == pytest.approx(-5.0)
    assert len(comp["warnings"]) == 2


def test_development_surfaces_sparse_and_excluded_ordinary_changes_without_veto(write: WriteRecord) -> None:
    draw = write(
        "sample",
        {
            **_comparison("dev_test"),
            "study": "clustering",
            "cells": {"join/<=1000": {"excluded": 20, "missing": 0, "same": 3, "different": 1, "flagged": 0}},
        },
    )
    key = sha256_file(draw)
    card = write("card", {**_card("dev_test", -0.25, [-0.5, 0.1]), "blind_draw_sha256": key})
    archive = write(
        "archive", {"draw_sha256": key, **{s: {"measured": True, "changed": 0} for s in ("bank", "pilot100")}}
    )
    result = write(
        "score",
        {
            "role": "dev_test",
            "study": "clustering",
            "draw_sha256": key,
            "status": "diagnostic",
            "missing_gold": {"split": {"supported": False, "population": 25}, "overall": {"supported": True}},
        },
    )
    report = decide(card, draw, result=result, archive=archive, review=None)
    assert report["status"] == "CLEAR"
    assert any("split" in message for message in report["warnings"])
    assert any("join/<=1000" in message for message in report["warnings"])


def test_count_change_clears_development_only_when_its_paired_event_cost_passes(write: WriteRecord) -> None:
    draw = write("drift", {**_comparison("dev_test"), "study": "clustering", "marginal_splits": {}})
    key = sha256_file(draw)
    card = write(
        "card", {**_card("dev_test", -0.3, [-0.5, -0.1]), "count_reviews": ["split"], "blind_draw_sha256": key}
    )
    archive = write(
        "archive", {"draw_sha256": key, **{s: {"measured": True, "changed": 0} for s in ("bank", "pilot100")}}
    )

    def status(event_review: dict[str, bool] | None) -> str:
        scored = {"study": "clustering", "role": "dev_test", "draw_sha256": key, "status": "diagnostic"}
        # A failed wrong-share diagnostic in one direction does not bind. The paired net cost does.
        scored["marginal_splits"] = {"supported": True, "wrong_rate": 0.6}
        if event_review is not None:
            scored["event_review"] = event_review
        result = write("score", scored)
        return decide(card, draw, result=result, archive=archive, review=None)["status"]

    assert status(None) == "HOLD"
    assert status({"supported": False, "passed": False}) == "HOLD"
    assert status({"supported": True, "passed": False}) == "HOLD"
    assert status({"supported": True, "passed": True}) == "CLEAR"


def test_decision_separates_warnings_required_reviews_and_binding_failures(write: WriteRecord) -> None:
    # A 270 + 22 + 10 profile has 2,920 more changed pairs than its one listed event.
    cells = {
        "join/<=1000": {"flagged": 8860, "excluded": 0},
        "split/<=1000": {"flagged": 5500, "excluded": 0},
    }
    draw = write("sample", {**_comparison("dev_test"), "study": "clustering", "cells": cells})
    key = sha256_file(draw)
    report = _card("dev_test", -0.25, [-0.5, 0.1])
    report.update(
        blind_draw_sha256=key,
        large_joins=[{"new_pairs": 5940}],
        snowball_splits=[{"new_pairs": 5500}],
        join_profiles=[_profile("j", 8860, unlisted_pairs=2920, events=["large_joins/0"])],
        split_profiles=[_profile("s", 5500, events=["snowball_splits/0"])],
    )
    card = write("card", report)
    result = write("score", {"role": "dev_test", "study": "clustering", "draw_sha256": key, "status": "investigate"})
    archive = write(
        "historical", {"draw_sha256": key, "pilot100": {"measured": False}, "bank": {"measured": True, "changed": 5}}
    )

    def review(verdict: str | None, ordinary: str | None, score_sha: str) -> Path:
        cases = {}
        if verdict:
            cases["join_profiles/0"] = {"verdict": "supported", "evidence": "all three fragments"}
            cases["split_profiles/0"] = {"verdict": verdict, "evidence": "named records B"}
        if ordinary:
            cases["concern/ordinary_missing_label"] = {
                "verdict": ordinary,
                "evidence": "paired study",
                "result_sha256": score_sha,
            }
        return write(
            "review",
            {
                "card_sha256": sha256_file(card),
                "cases": cases,
            },
        )

    def evaluate(verdict: str | None, ordinary: str | None = "supported") -> dict:
        cases = review(verdict, ordinary, sha256_file(result)) if verdict else None
        return decide(card, draw, result=result, archive=archive, review=cases)

    pending = evaluate(None)
    assert pending["status"] == "HOLD" and pending["required_cases"] == ["concern/ordinary_missing_label"]
    ordinary_only = review(None, "supported", sha256_file(result))
    pending = decide(card, draw, result=result, archive=archive, review=ordinary_only)
    assert pending["status"] == "HOLD" and "join_profiles/0" in pending["required_cases"]
    assert evaluate("harmful")["status"] == "STOP"
    assert evaluate("supported", None)["status"] == "HOLD"
    assert evaluate("supported", "unresolved")["status"] == "HOLD"
    assert evaluate("supported", "harmful")["status"] == "STOP"
    stale = review("supported", "supported", "older score")
    assert decide(card, draw, result=result, archive=archive, review=stale)["status"] == "HOLD"
    clear = evaluate("supported")
    assert clear["status"] == "CLEAR" and clear["warnings"]
    assert any("2920" in warning for warning in clear["warnings"])
    assert all("split" not in warning for warning in clear["warnings"])
    receipt = write("clear", clear)
    assert require_clear(receipt, "dev_test", "model", REFS)
    with pytest.raises(ValueError):
        require_clear(
            write("legacy", {k: v for k, v in clear.items() if k != "reviewed_profiles"}), "dev_test", "model", REFS
        )
    with pytest.raises(ValueError):
        require_clear(receipt, "dev_test", "another-model", REFS)
    write("card", {**report, "card_failures": ["B3 F1 fell"]})
    assert evaluate("supported")["status"] == "HOLD"
    assert "join_profiles/0" not in evaluate(None)["required_cases"]
    assert evaluate("harmful")["status"] == "STOP"

    final = _comparison("final_test")
    final_draw = write("linker", {**final, "study": "linker"})
    with pytest.raises(ValueError):
        decide(write("sealed", {**report, **final}), final_draw, result=result, archive=None, review=None)
    stopped = decide(
        write("sealed", {**report, **final, "card_failures": ["B3 F1 fell"]}),
        final_draw,
        result=None,
        archive=None,
        review=None,
    )
    assert stopped["status"] == "STOP"


def test_final_clearance_preserves_linker_coverage_warnings(write: WriteRecord) -> None:
    card = write("card", _card("final_test", -0.2, [-0.4, 0.1]))
    exclusion = "full linker eligibility excluded 2/2 paired changes"
    draw = write("draw", {**_comparison("final_test"), "study": "linker", "warnings": [exclusion]})
    result = write(
        "score",
        {
            "role": "final_test",
            "study": "linker",
            "draw_sha256": sha256_file(draw),
            "status": "clear",
            "linker_supported": True,
            "views": {"full": {"blocks": 2, "outcome": "parity"}, "initial_only": {"blocks": 1, "outcome": "parity"}},
        },
    )
    report = decide(card, draw, result=result, archive=None, review=None)
    assert report["status"] == "CLEAR"
    assert exclusion in report["warnings"]
    assert any("initial_only" in warning for warning in report["warnings"])
    assert not any("full" in warning for warning in report["warnings"] if warning != exclusion)


def test_worse_unhappiness_requires_the_owners_tradeoff_decision(write: WriteRecord) -> None:
    report = _card("final_test", 0.05, [0.01, 0.09])
    card = write("card", report)
    draw = write("draw", {**_comparison("final_test"), "study": "linker"})
    score = {"role": "final_test", "study": "linker", "draw_sha256": sha256_file(draw), "status": "clear"}
    result = write("result", {**score, "linker_supported": True})
    review = write(
        "review",
        {
            "card_sha256": sha256_file(card),
            "cases": {"author_loss": {"verdict": "supported", "evidence": "case review"}},
        },
    )
    assert decide(card, draw, result=result, archive=None, review=review)["status"] == "HOLD"

    def evaluate(**changes: str) -> dict:
        owner = write(
            "owner",
            {
                "card_sha256": sha256_file(card),
                "disposition": "accept_tradeoff",
                "owner": "Release owner",
                "approval_reference": "private approval 17",
                **changes,
            },
        )
        return decide(card, draw, result=result, archive=None, review=None, owner_decision=owner)

    with pytest.raises(ValueError):
        evaluate(card_sha256="another-card")
    with pytest.raises(ValueError):
        evaluate(approval_reference=" ")
    assert evaluate(disposition="reject")["status"] == "STOP"
    clear = evaluate()
    assert clear["status"] == "CLEAR" and not clear["improvement_established"]
    assert require_clear(write("clear", clear), "final_test", "model", REFS)
    # Previous clearances could record a positive estimate with only an ordinary review.
    previous = {k: v for k, v in clear.items() if not k.startswith("owner_")}
    with pytest.raises(ValueError):
        require_clear(write("previous", previous), "final_test", "model", REFS)
    # A clearance from before the coverage check also needs rescoring, even with owner approval.
    write("result", score)
    assert evaluate()["status"] == "HOLD"
    with pytest.raises(ValueError):
        require_clear(
            write("stale", {k: v for k, v in clear.items() if k != "linker_supported"}), "final_test", "model", REFS
        )

    write("card", {**report, "card_failures": ["cluster count"]})
    assert evaluate()["status"] == "STOP"
