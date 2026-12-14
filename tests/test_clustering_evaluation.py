"""Unhappiness calibration and paired comparisons of complete candidate fits."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from s2and._atomic_io import replace_json
from s2and._sha256 import sha256_file
from scripts.common.block_roles import load_block_roles
from scripts.common.identity_ledger import load_identity_ledger
from scripts.eps import compare_assignments, evaluate_clustering
from scripts.eps.clustering_metrics import block_score, compare_fits, first_names, select_eps
from scripts.intake.assign_block_roles import freeze_identity_roles
from scripts.intake.build_freeze_input import build_freeze_input
from scripts.intake.build_identity_evidence import build_identity_evidence
from tests.helpers import request_bundle
from tests.stage0_world import build_stage0_world
from tests.test_giant_eps_release import _complete_model
from tests.test_identity_ledger import DEPOSITED, GOLD, _build_evidence_inputs

pytestmark = pytest.mark.tooling


def test_calibration_pools_authors_and_counts_singleton_merges() -> None:
    # The two sparse blocks prefer 0.21. The block with ten repeated authors prefers 0.47.
    dense = {str(i): str(i // 2) for i in range(20)}
    sparse = {"a": "one", "b": "one", "c": "two"}
    split = block_score(dense, {sid: sid for sid in dense}, {})
    clean = block_score(dense, dense, {})
    mixed = block_score(sparse, dict.fromkeys(sparse, "all"), {})
    good = block_score(sparse, sparse, {})
    result = select_eps(
        {
            0.21: {"large": split, "small": good, "other": good},
            0.47: {"large": clean, "small": mixed, "other": mixed},
            0.73: {"large": block_score(dense, dict.fromkeys(dense, "all"), {}), "small": mixed, "other": mixed},
        }
    )
    assert result["selected_eps"] == 0.47
    assert not result["boundary_minimum"]
    assert result["changed_when_omitted"] == ["large"]
    assert result["leave_one_block_out_eps"]["large"] == 0.21
    # Only a draw omitting the dense block favors 0.21. Its exact probability is (2/3)^3.
    stability = result["eps_bootstrap"]
    wins = {row["eps"]: row["wins"] for row in stability["selections"]}
    assert sum(wins.values()) == stability["draws"]
    assert wins[0.21] / stability["draws"] == pytest.approx(8 / 27, abs=0.02)
    assert wins[0.73] == 0
    selected = result["curve"][1]
    assert result["leave_one_block_out_u_pts"] > selected["u_pts"]
    assert selected["singleton_swallowed_rate"] == 1
    assert selected["false_joins"] == 4
    assert selected["u_pts"] == pytest.approx(selected["mixing_cost_pts"])


def test_tied_minima_prefer_lower_eps_and_flag_grid_edge() -> None:
    gold = {"a": "one", "b": "one", "c": "two"}
    panel = {"one": block_score(gold, gold, {})}
    result = select_eps({0.55: panel, 0.29: panel})
    assert result["selected_eps"] == 0.29
    assert result["boundary_minimum"]
    assert result["leave_one_block_out_eps"] == {}
    assert result["eps_bootstrap"] is None


def test_false_joins_use_distinct_identities_and_full_canonical_first_names(tmp_path: Path) -> None:
    raw = {"1": "Alex", "2": "ALEX", "3": "Alex", "4": "A.", "5": "A", "6": "Alex"}
    request_bundle(tmp_path, "a west", [(sid, None) for sid in raw], first_names=raw)
    gold = {"1-0": "x", "2-0": "x", "3-0": "y", "4-0": "y", "5-0": "z"}
    assignments = {f"{sid}-0": "joined" for sid in raw}
    score = block_score(gold, assignments, first_names(tmp_path / "a_west", gold))
    assert score["false_joins"] == 8
    assert score["same_name_false_joins"] == 2
    assert score["within_cluster_pairs"] == 15


def test_bootstrap_pairs_whole_blocks_and_keeps_unlabeled_context() -> None:
    gold = {"a": "x", "b": "x"}
    good, bad = block_score(gold, gold, {}), block_score(gold, {"a": "a", "b": "b"}, {})
    unknown = block_score({}, {str(i): "one" for i in range(6001)}, {})
    left = {"a": good, "b": bad, "unknown": unknown}
    right = {"a": bad, "b": good, "unknown": unknown}
    result = compare_fits({42: left, 101: right}, {42: right, 101: left}, draws=500, seed=17)
    pooled = result["scopes"]["pooled"]
    assert (pooled["blocks"], pooled["scored_blocks"]) == (3, 2)
    assert pooled["ci95_pts"] == [0, 0]
    assert pooled["block_and_seed_sensitivity95_pts"] == [-50, 50]
    assert pooled["sign_reversals"] == ["a", "b"]
    large = result["scopes"]["6001-15000"]
    assert large["delta_u_pts"] is None
    assert large["by_seed"]["42"]["candidate"]["total_clusters"] == 1


def test_single_seed_spike_survives_averaging() -> None:
    gold = {str(i): str(i) for i in range(16)}
    clean = {"block": block_score(gold, gold, {})}
    partial = {"block": block_score(gold, gold | {"1": "0"}, {})}
    merged = {"block": block_score(gold, dict.fromkeys(gold, "one"), {})}
    base = {42: partial, 101: partial}
    both = {42: merged, 101: clean}
    result = compare_fits(both, base, draws=100, seed=1)
    assert result["false_join_spikes"] == [{"block": "block", "seed": 42, "before": 1, "after": 120}]
    assert result["block_contributions"]["block"]["mean_delta_false_joins"] == 59
    assert result["block_contributions"]["block"]["pooled_delta_u_pts"] == result["scopes"]["pooled"]["delta_u_pts"]
    assert result["scopes"]["pooled"]["ci95_pts"] is None


def test_bulk_origin_slice_reveals_a_regression_hidden_by_both_parent_groups() -> None:
    def score(size: int, collisions: int, *, merge_unlabeled: bool = False) -> dict[str, float]:
        gold = {str(i): str(i) for i in range(10)}
        assignments = {str(i): str(i) for i in range(size)}
        for i in range(collisions):
            assignments[str(2 * i + 1)] = str(2 * i)
        if merge_unlabeled:
            assignments.update(dict.fromkeys(map(str, range(10, 210)), "unlabeled"))
        return block_score(gold, assignments, dict.fromkeys(gold, "alex"))

    sizes = {"tiny": 1000, "medium": 6000, "slavic": 6001, "east": 15000}
    strata = {"medium": "1001-15000|Slavic", "slavic": "1001-15000|Slavic", "east": "1001-15000|East Asian"}
    ref = {b: score(n, 1 if b == "slavic" else 4) for b, n in sizes.items()}
    new = {b: score(n, 2, merge_unlabeled=b == "slavic") for b, n in sizes.items()}
    paired = compare_fits({42: new, 101: ref}, {42: ref, 101: ref}, draws=50, seed=17, strata=strata)
    scopes = paired["scopes"]
    assert scopes["<=6000"]["blocks"] == 2
    assert paired["unmeasured_upgrade_scopes"] == [">15000"]
    for key in ("pooled", "stratum/1001-15000|Slavic", "6001-15000", "6001-15000/East Asian"):
        assert not scopes[key]["by_seed"]["42"]["over_10pct_increase"]
    slavic = scopes["6001-15000/Slavic"]["by_seed"]
    assert slavic["42"]["over_3pct_drift"] and not scopes["6001-15000"]["by_seed"]["42"]["over_3pct_drift"]
    assert set(slavic["42"]["over_10pct_increase"]) == {"false_joins", "same_name_false_joins"}
    assert not slavic["101"]["over_10pct_increase"]
    frozen = compare_fits({42: new}, {42: ref}, draws=50, seed=17, strata=strata, frozen=True)
    assert frozen["scopes"]["6001-15000/Slavic"]["over_10pct_increase"] == slavic["42"]["over_10pct_increase"]


def test_better_refit_control_is_diagnostic_at_its_own_cut(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = build_stage0_world(tmp_path).ledger
    gold = {"a": "one", "b": "one", "c": "two", "d": "two"}
    assignments = {"base": {sid: sid for sid in gold}, "control": gold, "cand_1": gold}
    cuts = {"base": 0.4, "control": 0.5, "cand_1": 0.45}

    def panel(_ledger, role, root, model_sha, *, screen_limit):
        assert role == "dev_test"
        score = block_score(gold, assignments[root.name], {})
        return {cuts[root.name]: {"one": score, "two": score}}, screen_limit

    monkeypatch.setattr(evaluate_clustering, "_panel", panel)
    fits = []
    for arm, eps in cuts.items():
        for seed in (42, 101):
            path = tmp_path / f"{arm}-{seed}.json"
            replace_json(
                path,
                {
                    **ledger.bindings,
                    "role": "eps_cal",
                    "model_seed": seed,
                    "model_manifest_sha256": path.stem,
                    "head_parameters_sha256": evaluate_clustering.CONTROL_PARAMETERS_SHA256
                    if arm == "control"
                    else arm,
                    "recipe_sha256": arm,
                    "training_population_sha256": "common",
                    "linkage": {"linkage": "average"},
                    "selected_eps": eps,
                    "boundary_minimum": False,
                    "curve": [{"eps": e} for e in cuts.values()],
                    "batching_threshold": 15000,
                    "screen": True,
                },
            )
            fits.append([arm, str(path), arm])

    report = evaluate_clustering.compare(ledger, None, fits, draws=50, seed=42)
    assert report["versus_control"]["base"]["scopes"]["pooled"]["delta_u_pts"] == pytest.approx(50)
    assert report["versus_control"]["cand_1"]["scopes"]["pooled"]["delta_u_pts"] == pytest.approx(0)
    with pytest.raises(ValueError):
        evaluate_clustering.compare(ledger, None, [f for f in fits if f[0] != "control"], draws=50, seed=42)
    # Swapping a valid but unrelated refit into the control slot invalidates the comparison.
    with pytest.raises(ValueError):
        evaluate_clustering.compare(
            ledger, None, [*fits[:2], *[["control", path, root] for _, path, root in fits[:2]]], draws=50, seed=42
        )


def test_frozen_request_population_and_native_sweep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot, labels = _build_evidence_inputs(tmp_path)
    # The two appearances of GOLD in different roles must stay in the request but out of scoring.
    pq.write_table(
        pa.table(
            {
                "cluster_block_key": ["a lovelace"] * 3 + ["g hopper"],
                "corpus_paper_id": [1, 2, 3, 5],
                "position": [0] * 4,
                "orcid": [DEPOSITED, DEPOSITED, GOLD, GOLD],
                "split": ["development"] * 4,
                "scored": [True] * 4,
            }
        ),
        labels,
    )
    evidence = tmp_path / "evidence/manifest.json"
    build_identity_evidence(snapshot, labels, evidence.parent)
    source, blocks = tmp_path / "blocks.parquet", tmp_path / "freeze.parquet"
    pins = {"a lovelace": "eps_cal", "g hopper": "dev_test"}
    pq.write_table(pa.table({"cluster_block_key": list(pins), "split": ["development"] * 2}), source)
    build_freeze_input(evidence, source, blocks)
    path = tmp_path / "roles.json"
    replace_json(path, freeze_identity_roles(blocks, evidence, {"eps_cal": 1, "dev_test": 1}, extra_pins=pins))
    ledger = load_identity_ledger(evidence, load_block_roles(path))
    model = _complete_model(tmp_path, name_counts_index_root=tmp_path / "name_counts_index")
    model_sha = sha256_file(model / "manifest.json")
    common = [
        "--block-role-assignments",
        str(path),
        "--identity-evidence",
        str(evidence),
    ]
    run = [
        "sweep",
        *common,
        "--model-path",
        str(model),
        "--n-jobs=1",
        "--batching-threshold=15000",
        "--total-ram-bytes=1000000000",
        "--allow-full-run",
    ]
    calibration = [*run, "--sweep-root", str(tmp_path / "eps_cal"), "--eps-values", "0.27", "0.49"]
    evaluate_clustering.main(calibration)
    evaluate_clustering.main(calibration)  # Resume without overwriting a completed block.
    with pytest.raises(ValueError):
        evaluate_clustering.main([*calibration, "0.65"])
    with monkeypatch.context() as context:
        context.setattr(evaluate_clustering, "DISTANCE_POLICY_VERSION", -1)
        with pytest.raises(ValueError):
            evaluate_clustering.main(calibration)
    grid, _ = evaluate_clustering._panel(ledger, "eps_cal", tmp_path / "eps_cal", model_sha)
    # The provisional model EPS (0.5) is part of neither the grid nor the frozen replay.
    assert set(grid) == {0.27, 0.49}
    assert grid[0.27]["a lovelace"]["mentions"] == 2
    assert grid[0.27]["a lovelace"]["signatures"] == 4
    with pytest.raises(ValueError):
        evaluate_clustering._panel(ledger, "eps_cal", tmp_path / "eps_cal", "other model")
    with pytest.raises(ValueError):
        evaluate_clustering._blocks(ledger, "final_test")
    result = tmp_path / "calibration.json"
    replace_json(
        result,
        {
            **ledger.bindings,
            "role": "eps_cal",
            "batching_threshold": 15000,
            "model_manifest_sha256": model_sha,
            **select_eps(grid),
        },
    )
    evaluate_clustering.main([*run, "--sweep-root", str(tmp_path / "dev_test"), "--calibration", str(result)])
    dev, _ = evaluate_clustering._panel(ledger, "dev_test", tmp_path / "dev_test", model_sha)
    assert list(dev) == [select_eps(grid)["selected_eps"]]
    assert next(iter(dev.values()))["g hopper"]["mentions"] == 0
    wrong_role = tmp_path / "wrong_role.json"
    replace_json(wrong_role, {"blocks": {"a lovelace": "outside_dev_test.parquet"}})
    with pytest.raises(ValueError, match="dev_test"):
        evaluate_clustering._reference(ledger, wrong_role)
    ref = tmp_path / "archive"
    replace_json(ref / "g hopper.json", {"5-0": "x"})
    # A bare partition has no ORCID-hidden ledger binding. Only the card's diagnostic accepts one.
    with pytest.raises(ValueError):
        evaluate_clustering._reference(ledger, ref)
    evaluate_clustering._reference(ledger, tmp_path / "dev_test/assignments.json")
    bound = tmp_path / "bound"
    replace_json(bound / "g hopper.json", {"wrong": "x"})
    replace_json(
        bound / "assignments.json",
        {
            **ledger.bindings,
            "role": "dev_test",
            "orcid_hidden": True,
            "blocks": {"g hopper": "g hopper.json"},
            "sha256": {"g hopper": sha256_file(bound / "g hopper.json")},
        },
    )
    with pytest.raises(ValueError, match="coverage"):
        evaluate_clustering._reference(ledger, bound / "assignments.json")
    report = tmp_path / "card.json"
    compare_assignments.main(
        [
            *common,
            "--role=dev_test",
            "--candidate",
            str(tmp_path / "dev_test/assignments.json"),
            "--incumbent",
            str(ref),
            "--output-json",
            str(report),
        ]
    )
    assert json.loads(report.read_bytes())["pooled"]["signatures"] == 1
