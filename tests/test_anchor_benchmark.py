"""Anchor-mention benchmark draw, scoring and selection rules, and isolation of its landed answers."""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.eps.anchor_benchmark import (
    SCENARIOS,
    Anchor,
    Block,
    activated,
    allocate,
    cal_select,
    dev_eval,
    draw_anchors,
    find_missing_judgments,
    hash_int,
    inclusion,
    kish,
    resolve_verdicts,
    score_systems,
    stratum,
)
from scripts.intake._release_cases import _case_index, land_anchor_judgments

pytestmark = pytest.mark.tooling
SNAPSHOT = "2026-12-13"


def test_allocation_keeps_one_anchor_per_nonempty_stratum() -> None:
    assert allocate([100, 3, 0]) == [5, 1, 0]
    assert allocate([1, 1, 100]) == [1, 1, 4]  # The floor of one forces a removal from the largest excess.
    assert allocate([10, 10, 1]) == [3, 2, 1]  # Equal deficits go to the earlier stratum.
    assert allocate([2, 0, 1]) == [2, 0, 1]
    assert allocate([0, 0, 0]) == [0, 0, 0]
    assert kish([10, 10, 1], [3, 2, 1]) == pytest.approx(441 / (100 / 3 + 50 + 1))
    strata = {f"i{n}": "initial_only" for n in range(10)} | {f"f{n}": "full_name_only" for n in range(10)}
    anchors = draw_anchors("b", strata | {"a": "full_name+affil"}, role="cal_select", snapshot=SNAPSHOT)
    assert sorted(a.p for a in anchors.values()) == [Fraction(1, 5)] * 2 + [Fraction(3, 10)] * 3 + [1]


def test_strata_and_hash_encoding() -> None:
    assert stratum("J", "R", ["Ai2"]) == "initial_only"
    assert stratum(None, None, []) == "initial_only"
    assert stratum("Jo", None, [" ", None]) == "full_name_only"
    assert stratum("J.", "Ro", ["Ai2"]) == "full_name+affil"
    assert hash_int(1, "é") == int(hashlib.sha256('[1,"é"]'.encode()).hexdigest(), 16)


def test_member_uniform_nests_and_an_empty_pool_adds_nothing() -> None:
    hits = 0
    for j in range(3000):
        low = activated("b", "m", f"s{j}", Fraction(1, 3), snapshot=SNAPSHOT)
        assert not low or activated("b", "m", f"s{j}", Fraction(1, 2), snapshot=SNAPSHOT)
        assert activated("b", "m", f"s{j}", Fraction(1), snapshot=SNAPSHOT)
        assert not activated("b", "m", f"s{j}", Fraction(0), snapshot=SNAPSHOT)
        hits += low
    assert hits / 3000 == pytest.approx(1 / 3, abs=0.03)
    alone = Block("b", "other", {"m": Anchor("initial_only", 2, 1, 0)}, {"inc": {"m": 0, "x": 1}}, {})
    assert not find_missing_judgments([alone], {}, snapshot=SNAPSHOT)
    assert score_systems([alone], {}, snapshot=SNAPSHOT)["U"].eq(0).all()


def _two_system_block() -> Block:
    partitions = {"inc": {"a": 0, "b": 0, "c": 0, "d": 1}, "new": {"a": 0, "b": 0, "c": 1, "d": 1}}
    return Block("b", "other", {"a": Anchor("full_name_only", 4, 1, 0)}, partitions, {"a": frozenset({"d"})})


def test_scores_drop_uncertain_for_every_system_and_flip_it_consistently() -> None:
    verdicts = resolve_verdicts(
        [("b", "b", "a", "same"), ("b", "a", "b", "uncertain"), ("b", "a", "c", "same"), ("b", "c", "a", "different")]
    )
    verdicts[("b", "a", "d")] = "different"
    assert verdicts[("b", "a", "b")] == "same" and verdicts[("b", "a", "c")] == "uncertain"
    scores = score_systems([_two_system_block()], verdicts, snapshot=SNAPSHOT).set_index(["scenario", "system"])
    expected = {
        ("primary", "inc"): (1, 1, 0),
        ("primary", "new"): (1, 1, 0),
        ("all_same", "inc"): (1, 1, 0),
        ("all_same", "new"): (1, 2 / 3, 1 / 3),
        ("all_different", "inc"): (2 / 3, 1, 0.5),
        ("all_different", "new"): (1, 1, 0),
    }
    for key, values in expected.items():
        assert tuple(scores.loc[key, ["P", "R", "U"]]) == pytest.approx(values)
    del verdicts[("b", "a", "d")]
    with pytest.raises(ValueError):
        score_systems([_two_system_block()], verdicts, snapshot=SNAPSHOT)


def test_adding_a_system_only_activates_new_pairs() -> None:
    sids = [f"s{n:02d}" for n in range(40)]
    incumbent = {"m": 0} | {s: 0 if n < 30 else n + 1 for n, s in enumerate(sids)}
    contender = {"m": 0} | {s: 0 if 25 <= n < 35 else n + 1 for n, s in enumerate(sids)}
    anchors = {"m": Anchor("full_name_only", 41, 1, 0)}

    def block(partitions: dict[str, dict[str, int]]) -> Block:
        return Block("b", "other", anchors, partitions, {"m": frozenset({"s39"})})

    one, both = block({"inc": incumbent}), block({"inc": incumbent, "new": contender})
    pi = inclusion(both, "m", {"inc": {0: {"m", *sids[:30]}}, "new": {0: {"m", *sids[25:35]}}})
    assert (pi["s00"], pi["s25"], pi["s32"], pi["s39"]) == (Fraction(1, 2), 1, 1, 1)
    verdicts = dict.fromkeys(find_missing_judgments([one], {}, snapshot=SNAPSHOT), "different")
    score_systems([one], verdicts, snapshot=SNAPSHOT)
    added = find_missing_judgments([both], verdicts, snapshot=SNAPSHOT)
    assert {("b", "m", s) for s in sids[30:35]} <= added and not added & verdicts.keys()
    assert find_missing_judgments([both], {}, snapshot=SNAPSHOT) == verdicts.keys() | added
    with pytest.raises(ValueError):
        score_systems([both], verdicts, snapshot=SNAPSHOT)


def _scores(u: dict[str, list[float]], bands: list[str], names: list[str], flips: dict | None = None) -> pd.DataFrame:
    """One anchor with p = 1 per single-signature block, so each block mean is that anchor's U."""
    rows = []
    for scenario in SCENARIOS:
        for system, values in u.items():
            for name, band, value in zip(names, bands, (flips or {}).get((scenario, system), values), strict=True):
                rows.append(
                    {
                        **dict(block=name, band=band, origin="other", anchor="m", stratum="full_name_only"),
                        **dict(gold_orcid=False, p=1.0, size=1, pairs=1, uncertain=0, mass=1.0, uncertain_mass=0.0),
                        **dict(scenario=scenario, system=system, P=1.0, R=1 - value, U=value),
                    }
                )
    return pd.DataFrame(rows)


def test_cal_select_weights_bands_equally_and_retains_an_unsupported_minimum() -> None:
    names = ["a", "b", "c", "d"]
    bands = ["<=1000", ">15000", ">15000", ">15000"]
    u = {"inc": [0.5] * 4, "cand": [0.1, 0.5, 0.5, 0.5]}
    report = cal_select(_scores(u, bands, names), grid=["inc", "cand"], incumbent="inc", draws=200)
    assert report["points_u"]["cand"] == pytest.approx(0.3)  # Pooling blocks would give 0.4.
    assert report["selected"] == "cand"
    flipped = _scores(u, bands, names, {("all_same", "cand"): [0.9] * 4})
    assert cal_select(flipped, grid=["inc", "cand"], incumbent="inc", draws=200)["retained_incumbent"]
    noisy = _scores({"inc": [0.7] * 4, "cand": [0.1, 1.0, 0.7, 0.7]}, [">15000"] * 4, names)
    report = cal_select(noisy, grid=["inc", "cand"], incumbent="inc", draws=2000)
    assert report["minimum"] == "cand" and report["selected"] == "inc"
    tie = _scores({"cand": [0.5] * 4, "inc": [0.5] * 4}, bands, names)
    assert cal_select(tie, grid=["cand", "inc"], incumbent="inc")["minimum"] == "inc"
    incomplete = _scores(u, bands, names)
    incomplete = incomplete[~((incomplete["system"] == "cand") & (incomplete["block"] == "a"))]
    with pytest.raises(ValueError):
        cal_select(incomplete, grid=["inc", "cand"], incumbent="inc", draws=50)
    with pytest.raises(ValueError):
        Block("b", "other", {"m": Anchor("initial_only", 5, 1, 0)}, {"inc": {"m": 0, "x": 1}}, {})


def test_dev_eval_claims_only_a_supported_gain_and_reports_the_exposure_exclusion() -> None:
    names = ["h wang", "x a", "x b", "x c"]
    bands = [">15000"] * 4
    clear = dev_eval(
        _scores({"inc": [0.5] * 4, "cand": [0.1, 0.4, 0.4, 0.4]}, bands, names),
        [],
        contender="cand",
        incumbent="inc",
        draws=500,
    )
    assert clear["selected"] == "cand" and not clear["reversal"]
    driven = dev_eval(
        _scores({"inc": [0.5] * 4, "cand": [0.1, 0.55, 0.55, 0.55]}, bands, names),
        [],
        contender="cand",
        incumbent="inc",
        draws=500,
    )
    assert driven["selected"] == "inc" and driven["reversal"]
    assert driven["excluding_training14"]["blocks"] == 3


def test_landed_anchor_answers_stay_out_of_historical_case_views(tmp_path: Path) -> None:
    judgments = tmp_path / "judgments"
    (judgments / "anchors").mkdir(parents=True)
    schema = pa.schema(
        [
            *[(name, pa.string()) for name in ("block", "source", "kind", "reference")],
            ("ids", pa.list_(pa.string())),
            ("answer", pa.string()),
            ("shown_count", pa.int64()),
            ("target", pa.list_(pa.string())),
            ("historical_backing", pa.string()),
            ("historical_role", pa.string()),
            ("historical_request_size", pa.int64()),
            ("historical_size_band", pa.string()),
            ("surname_origin", pa.string()),
            ("gold_source_split", pa.string()),
            ("study", pa.string()),
        ]
    )
    old = {"block": "b crane", "source": "v483", "kind": "direct", "reference": "r", "ids": ["x", "y"]}
    pq.write_table(
        pa.Table.from_pylist([old | {"answer": "same", "study": "v14"}], schema=schema), judgments / "cases.parquet"
    )
    (judgments / "source-signatures.json").write_text(json.dumps({"b crane": "anchors/shared.arrow"}), encoding="utf-8")
    pq.write_table(
        pa.table(
            {k: pa.array([], pa.string()) for k in ("corpus_paper_id", "position", "first", "last", "anchor_status")}
        ),
        judgments / "november-anchors.parquet",
    )
    common = {"block": "b crane", "cohort": "december", "size": 3, "origin": "other", "role": "cal_select"}
    answers = [
        common | {"ids": ["22-0", "21-0"], "answer": "same"},
        common | {"ids": ["21-0", "23-0"], "answer": "uncertain"},
    ]
    bylines = {
        "b crane": [
            {
                "signature_id": f"{n}-0",
                "paper_id": str(n),
                "author_position": 0,
                "author_first": "B",
                "author_last": "Crane",
            }
            for n in (21, 22, 23)
        ]
    }
    options = {"snapshot": SNAPSHOT, "evidence_version": "v1"}
    assert land_anchor_judgments(judgments, answers, bylines, **options) == {"landed": 1, "abstained": 1}
    landed = pq.read_table(judgments / "cases.parquet").to_pylist()[-1]
    assert landed["source"] == landed["study"] == "anchor_v1" and landed["ids"] == ["21-0", "22-0"]
    assert landed["reference"] == hashlib.sha256(b'["2026-12-13","b crane",["21-0","22-0"],"v1"]').hexdigest()
    assert json.loads((judgments / "source-signatures.json").read_bytes()) == {
        "b crane": {"v483": "anchors/shared.arrow", "anchor_v1": "anchors/anchor_v1-b_crane.arrow"}
    }
    with pa.memory_map(str(judgments / "anchors/anchor_v1-b_crane.arrow")) as source:
        assert pa.ipc.open_file(source).read_all().column("author_block").to_pylist() == ["b crane"] * 3
    for retry in (answers, [common | {"ids": ["21-0", "99-0"], "answer": "same"}]):
        with pytest.raises(ValueError):
            land_anchor_judgments(judgments, retry, bylines, **options)
    # A later round adds questions to the same block and keeps one byline per original ID.
    later = [common | {"ids": ["21-0", "23-0"], "answer": "different"}]
    assert land_anchor_judgments(judgments, later, bylines, **options) == {"landed": 1, "abstained": 0}
    with pa.memory_map(str(judgments / "anchors/anchor_v1-b_crane.arrow")) as source:
        assert pa.ipc.open_file(source).read_all().num_rows == 3
    coverage = _case_index(judgments, tmp_path / "links", {}, {"b crane"})
    assert coverage["excluded"] == {"anchor_benchmark": 2, "protected_or_unknown": 1}
