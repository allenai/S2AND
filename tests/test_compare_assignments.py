from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest

from s2and._sha256 import sha256_file
from scripts.eps import compare_assignments as compare

pytestmark = pytest.mark.tooling


def _block(prefix: str, sizes: list[int]) -> dict[str, str]:
    """Assign consecutive signatures to clusters of the given sizes."""
    assignments = {}
    for cluster, size in enumerate(sizes):
        for index in range(size):
            assignments[f"{prefix}{cluster}_{index}"] = f"c{cluster}"
    return assignments


def test_inference_budget_uses_the_whole_paired_workload() -> None:
    def timed(incremental: int, threads: int = 1) -> dict:
        return {
            "timing": {"n_jobs": threads, "runs": 3, "total_ram_bytes": 1_000_000_000},
            "blocks": {
                "small": {"queries": ["s"], "timing": {"full_ns": [4, 4, 4], "incremental_ns": [6, 6, 6]}},
                "giant": {"queries": ["g"], "timing": {"full_ns": [80, 800, 70], "incremental_ns": [incremental] * 3}},
            },
        }

    reference = timed(10)
    assert compare._inference_budget(timed(20), reference)["passed"]
    assert not compare._inference_budget(timed(21), reference)["passed"]
    with pytest.raises(ValueError):
        compare._inference_budget(timed(10, threads=2), reference)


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


def test_author_f1_distinguishes_unequal_authors_and_renders_both_author_metrics() -> None:
    gold = {"b": {"a1": "A", "a2": "A", "b1": "B"}}
    incumbent = {"b": {"a1": "x", "a2": "x", "b1": "y"}}
    candidate = {"b": {"a1": "x", "a2": "x", "b1": "x"}}
    report = compare.compare(candidate, incumbent, gold)
    assert report["pooled"]["author"]["delta_author_f1_pts"] == pytest.approx(-100.0 / 3.0)
    assert report["pooled"]["b3_with_singletons"]["delta_pts"]["b3_f1"] == pytest.approx(-200.0 / 7.0)
    rendered = compare.render_markdown(report)
    assert "-33.33" in rendered
    assert f"{report['pooled']['author']['delta_log1p_unhappiness_pts']:+.2f}" in rendered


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
    # A count change asks for a blind review of the joins and the splits. It is never a failed bar.
    assert report["count_reviews"] == ["join", "split"]
    assert any(audit.startswith("<=1000: cluster count changed") for audit in report["required_audits"])
    assert not any("cluster count" in failure for failure in report["card_failures"])


def test_exact_two_percent_drift_and_fragment_floor_and_snowball_merges() -> None:
    # 50 incumbent clusters -> 51 candidate clusters is exactly +2.00% and must not trip > 2%.
    inc = {f"s{i}": f"c{i}" for i in range(50)}
    cand = {**inc, "s0": "c0", "s1": "c1"}
    inc["s50"] = "c0"
    cand["s50"] = "c50"
    gold = {"b": {"s0": "A", "s50": "A"}}
    report = compare.compare({"b": cand}, {"b": inc}, gold)
    assert report["count_reviews"] == []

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


def test_missing_cluster_ids_cannot_silently_form_a_single_cluster(tmp_path: Path) -> None:
    pd.DataFrame({"signature_id": ["a", "b"], "cluster_id": [None, None]}).to_parquet(tmp_path / "a lee.parquet")
    with pytest.raises(ValueError, match="cluster IDs"):
        compare.read_assignments(tmp_path)


def test_directional_audits_are_independent_of_top_and_cover_every_fragment() -> None:
    prior = _block("a", [270, 22, 10, 10])
    split = _block("b", [270, 10, 10])
    c = {"a": dict.fromkeys(prior, "one"), "b": split}
    i = {"a": prior, "b": dict.fromkeys(split, "one")}
    labels = {"a": {"a0_0": "p", "a2_0": "q"}}
    report = compare.compare(c, i, labels, top=1)
    detailed = compare.compare(c, i, labels, top=50)
    assert report["flags"] == detailed["flags"]
    assert report["large_joins"][0]["fragments"] == ["c0", "c1"]
    assert report["snowball_splits"][0]["fragments"] == ["c0", "c1", "c2"]
    assert report["split_profiles"][0]["events"] == ["snowball_splits/0"]
    assert report["join_profiles"][0]["gold_harm_pairs"] == 1  # The adverse pair is outside the listed event.
    assert report["pooled"]["new_split_pairs"] == 5500
    # Four clusters become five in the reverse comparison. A rise also reviews both directions.
    assert compare.compare(i, c, labels)["count_reviews"] == ["join", "split"]


def test_profile_reviews_group_events_without_losing_small_fragments_or_crossing_blocks() -> None:
    parts = _block("s", [270, 25, 22, 10])
    merged = dict.fromkeys(parts, "one")
    report = compare.compare(
        {"a": merged, "b": merged, "c": parts},
        {"a": parts, "b": parts, "c": merged},
        {"c": {"s0_0": "p", "s3_0": "p"}},
        top=1,
        shareable_titles={"a": {"s0_0", "s1_1"}, "b": set(), "c": set()},
    )
    assert len(report["large_joins"]) == 4
    joins = report["join_profiles"]
    assert [case["block"] for case in joins] == ["a", "b"]
    assert joins[0]["events"] == ["large_joins/0", "large_joins/2"]
    assert joins[0]["fragment_sizes"] == [270, 25, 22, 10]
    assert joins[0]["unlisted_fragments"] == 1
    assert joins[0]["unlisted_pairs"] == 25 * 22 + 10 * (270 + 25 + 22)
    assert joins[0]["shareable_titles"] == [1, 1, 0, 0]
    assert report["split_profiles"][0]["gold_harm_pairs"] == 1


def test_card_prints_to_a_redirected_windows_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)
    compare._emit("| Δ Author F1 | B³ |")
    assert stream.buffer.getvalue().decode() == "| Δ Author F1 | B³ |\n"


def test_small_join_of_distinct_gold_authors_is_reviewed() -> None:
    # 30 x 10 new pairs stay far below the size threshold. Only the Gold conflict queues the review.
    parts = _block("s", [30, 10])
    merged = dict.fromkeys(parts, "one")
    gold = {sid: "first" if sid.startswith("s0") else "second" for sid in parts}
    report = compare.compare({"a": merged, "b": merged}, {"a": parts, "b": parts}, {"a": gold})
    assert not report["large_joins"]
    [case] = report["join_profiles"]
    assert (case["block"], case["gold_harm_pairs"], case["events"]) == ("a", 300, [])
    assert any(audit.startswith("Review 1 of 1 flagged whole profiles") for audit in report["required_audits"])
    # The reverse comparison splits one Gold author, which the blind study covers instead.
    assert not compare.compare({"a": parts}, {"a": merged}, {"a": dict.fromkeys(parts, "first")})["split_profiles"]


def test_title_coverage_requires_both_permission_and_a_nonempty_title(tmp_path: Path) -> None:
    papers = pa.table({"paper_id": ["1", "2", "3", "4"], "title": ["Public", "Private", " ", None]})
    path = tmp_path / "papers.arrow"
    with pa.ipc.new_file(str(path), papers.schema) as writer:
        writer.write_table(papers)
    manifest = {"paths": {"papers": path.name}, "files": {"papers": {"sha256": sha256_file(path)}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert compare._permitted_titles(tmp_path, frozenset({"1", "3", "4"})) == {"1"}


def test_blind_changes_reconcile_against_all_unordered_pairs() -> None:
    from itertools import combinations

    from scripts.eps.changes import draw_changes

    new = {str(i): str(i % 3) for i in range(15)}
    old = {str(i): str(i // 4) for i in range(15)}
    labels = {str(i): str(i % 2) for i in range(8)}
    eligible = set(new) - {"11"}
    draw = draw_changes({"b": new}, {"b": old}, {"b": labels}, {"b": eligible}, seed=53)
    for direction, left, right in [("join", new, old), ("split", old, new)]:
        expected = {frozenset((a, b)) for a, b in combinations(new, 2) if left[a] == left[b] and right[a] != right[b]}
        known = {p for p in expected if p <= labels.keys()}
        same = sum(labels[a] == labels[b] for a, b in known)
        missing = {p for p in expected - known if p <= eligible}
        cell = draw["cells"][direction + "/<=1000"]
        assert (cell["same"], cell["different"], cell["missing"], cell["excluded"]) == (
            same,
            len(known) - same,
            len(missing),
            len(expected - known - missing),
        )
        actual = [
            frozenset([r["query_signature_id"], *r["targets"]["pair"]])
            for r in draw["decisions"]
            if r["direction"] == direction
        ]
        assert len(actual) == len(missing)
        assert set(actual) == missing


def test_ordinary_draw_excludes_whole_flagged_profiles_and_weights_the_rest() -> None:
    from scripts.eps.changes import draw_changes

    old = _block("b", [260, 10, 10, 12, 8])
    new = {s: ("flag" if c in {"c0", "c1", "c2"} else "ordinary") for s, c in old.items()}
    draw = draw_changes({"b": new}, {"b": old}, {"b": {}}, {"b": set(new)}, seed=21)
    cell = draw["cells"]["join/<=1000"]
    assert cell["flagged"] == 5300 and cell["missing"] == 96
    assert len(draw["decisions"]) == 50
    assert all(
        row["inclusion_probability"] == 50 / 96 and new[row["query_signature_id"]] == "ordinary"
        for row in draw["decisions"]
    )
    assert len({(r["query_signature_id"], *r["targets"]["pair"]) for r in draw["decisions"]}) == 50
