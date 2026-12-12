from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.eps import compare_assignments as compare

pytestmark = pytest.mark.tooling


def _block(prefix: str, sizes: list[int]) -> dict[str, str]:
    """Assign consecutive signatures to clusters of the given sizes."""
    assignments = {}
    for cluster, size in enumerate(sizes):
        for index in range(size):
            assignments[f"{prefix}{cluster}_{index}"] = f"c{cluster}"
    return assignments


@pytest.mark.parametrize("side", ["incumbent", "request"])
def test_compare_requires_identical_signature_ids(side: str) -> None:
    candidate = {"b": {"s1": "x", "s2": "x"}}
    incumbent = {"b": {"s1": "x", "s2": "y"}}
    requests = {"b": {"s1", "s2"}}
    if side == "incumbent":
        incumbent["b"] = {"s1": "x"}
    else:
        requests["b"] = {"s1", "s2", "s3"}
    with pytest.raises(ValueError, match=f"Candidate and {side} signature IDs differ for 'b'"):
        compare.compare(candidate, incumbent, {}, requests=requests)


def test_author_unhappiness_charges_a_crossed_swap_150_points() -> None:
    gold = {"b": {"a1": "A", "a2": "A", "b1": "B", "b2": "B"}}
    incumbent = {"b": {"a1": "x", "a2": "x", "b1": "y", "b2": "y"}}
    candidate = {"b": {"a1": "x", "b1": "x", "a2": "y", "b2": "y"}}
    report = compare.compare(candidate, incumbent, gold)
    assert report["pooled"]["author"]["delta_unhappiness_pts"] == pytest.approx(150.0)
    assert report["pooled"]["b3_repeated"]["delta_pts"]["b3_f1"] == pytest.approx(-50.0)
    assert report["pooled"]["author"]["delta_author_f1_pts"] == pytest.approx(-50.0)
    assert any("author unhappiness rose" in flag for flag in report["flags"])


def test_author_f1_distinguishes_unequal_authors_and_renders_legacy_json() -> None:
    gold = {"b": {"a1": "A", "a2": "A", "b1": "B"}}
    incumbent = {"b": {"a1": "x", "a2": "x", "b1": "y"}}
    candidate = {"b": {"a1": "x", "a2": "x", "b1": "x"}}
    report = compare.compare(candidate, incumbent, gold)
    assert report["pooled"]["author"]["delta_author_f1_pts"] == pytest.approx(-100.0 / 3.0)
    assert report["pooled"]["b3_with_singletons"]["delta_pts"]["b3_f1"] == pytest.approx(-200.0 / 7.0)
    legacy = {
        **report,
        "pooled": {
            **report["pooled"],
            "author": {k: v for k, v in report["pooled"]["author"].items() if k != "delta_author_f1_pts"},
        },
        "bands": {
            band: {
                **sec,
                "author": {k: v for k, v in sec["author"].items() if k != "delta_author_f1_pts"},
            }
            for band, sec in report["bands"].items()
        },
    }
    rendered = compare.render_markdown(legacy)
    assert "| n/a |" in rendered


def test_bands_pool_every_block_and_census_finds_labeled_and_unlabeled_joins() -> None:
    # Small block: a labeled Ferrari-like join of two gold authors, 113 x 124 new pairs.
    small_incumbent = _block("s", [113, 124, 3])
    small_candidate = {
        signature: "joined" if cluster != "c2" else "c2" for signature, cluster in small_incumbent.items()
    }
    small_gold = {signature: "orcid-modena" for signature in small_incumbent if signature.startswith("s0_")}
    small_gold |= {signature: "orcid-turin" for signature in small_incumbent if signature.startswith("s1_")}
    # Mid block without gold: an unlabeled join of two 100-signature clusters.
    mid_incumbent = _block("m", [100, 100, *[1] * 801])
    mid_candidate = {
        signature: "joined" if cluster in {"c0", "c1"} else cluster for signature, cluster in mid_incumbent.items()
    }
    # Giant block with gold: unchanged.
    giant = _block("g", [15001])
    giant_gold = {signature: "orcid-g" for signature in list(giant)[:10]}
    candidate = {"small": small_candidate, "mid": mid_candidate, "giant": giant}
    incumbent = {"small": small_incumbent, "mid": mid_incumbent, "giant": giant}

    report = compare.compare(candidate, incumbent, {"small": small_gold, "giant": giant_gold}, top=5)

    bands = report["bands"]
    assert [bands[band]["blocks"] for band in compare.BANDS] == [1, 1, 1]
    assert bands["1001-15000"]["signatures"] == 1001
    # The zero-gold block counts toward clusters and joins, but has no B3.
    assert (bands["1001-15000"]["candidate_clusters"], bands["1001-15000"]["incumbent_clusters"]) == (802, 803)
    assert bands["1001-15000"]["b3_repeated"]["candidate"] is None
    pooled = report["pooled"]
    assert pooled["signatures"] == 240 + 1001 + 15001
    assert (pooled["candidate_clusters"], pooled["incumbent_clusters"]) == (2 + 802 + 1, 3 + 803 + 1)
    assert pooled["new_join_pairs"] == 113 * 124 + 100 * 100
    assert pooled["cluster_drift_pct"] == pytest.approx(100 * (805 / 807 - 1))
    labeled, unlabeled = report["large_joins"]
    assert (labeled["block"], labeled["new_pairs"], labeled["distinct_gold_orcids"]) == ("small", 113 * 124, True)
    assert labeled["gold_orcids"] == [["orcid-turin"], ["orcid-modena"]]
    assert (unlabeled["block"], unlabeled["new_pairs"], unlabeled["distinct_gold_orcids"]) == ("mid", 10000, False)
    assert report["top_joins"] == report["large_joins"]
    assert any("2 new joins exceed 5000" in flag for flag in report["flags"])
    assert any(flag.startswith("<=1000: cluster count drifted") for flag in report["flags"])


def test_exact_two_percent_drift_and_fragment_floor_and_snowball_merges() -> None:
    # 50 incumbent clusters -> 51 candidate clusters is exactly +2.00% and must not trip > 2%.
    inc = {f"s{i}": f"c{i}" for i in range(50)}
    cand = {**inc, "s0": "c0", "s1": "c1"}
    inc["s50"] = "c0"
    cand["s50"] = "c50"
    gold = {"b": {"s0": "A", "s50": "A"}}
    report = compare.compare({"b": cand}, {"b": inc}, gold)
    assert not any("cluster count drifted" in flag for flag in report["flags"])

    # Routine 3 x 2,501 attachment is below min_fragment_size=20 and not flagged;
    # 80 x 30 snowball has 0 pairs > 5,000 individually (30*30=900) yet 2,844,000 total new pairs.
    inc_giant = _block("g", [2501, 3])
    cand_giant = dict.fromkeys(inc_giant, "one")
    inc_snow = _block("w", [30] * 80)
    cand_snow = dict.fromkeys(inc_snow, "snowball")
    snow_gold = {"w0_0": "orcid-1", "w0_1": "orcid-1", "w1_0": "orcid-2", "w1_1": "orcid-2"}
    r2 = compare.compare(
        {"giant": cand_giant, "snow": cand_snow},
        {"giant": inc_giant, "snow": inc_snow},
        {"snow": snow_gold},
    )
    assert r2["large_joins"] == []
    assert len(r2["snowball_merges"]) == 1
    assert r2["snowball_merges"][0]["block"] == "snow"
    assert r2["snowball_merges"][0]["new_pairs"] == 80 * 79 // 2 * 900
    assert r2["snowball_merges"][0]["distinct_gold_orcids"] is True
    assert any("snowball clusters exceed 5000" in flag for flag in r2["flags"])


def test_expected_blocks_rejects_omitted_frozen_block_and_unscored_gold_flags() -> None:
    cand = {"a": {"s1": "c0", "s2": "c0"}}
    inc = {"a": {"s1": "c0", "s2": "c0"}}
    with pytest.raises(ValueError, match="do not match expected role blocks"):
        compare.compare(cand, inc, {}, expected_blocks={"a", "missing_giant"})
    report = compare.compare(cand, inc, {})
    assert any("unavailable" in flag for flag in report["flags"])
    assert "No bar failed." not in compare.render_markdown(report)


def test_read_assignments_accepts_directories_and_manifests(tmp_path: Path) -> None:
    folder = tmp_path / "blocks"
    folder.mkdir()
    (folder / "a smith.json").write_text(json.dumps({"s1": "x", "s2": 7}), encoding="utf-8")
    pd.DataFrame({"signature_id": ["t1"], "cluster_id": ["y"]}).to_parquet(folder / "b lee.parquet")
    expected = {"a smith": {"s1": "x", "s2": "7"}, "b lee": {"t1": "y"}}
    assert compare.read_assignments(folder) == expected
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"blocks": {"a smith": "blocks/a smith.json", "b lee": "blocks/b lee.parquet"}}), encoding="utf-8"
    )
    assert compare.read_assignments(manifest) == expected
