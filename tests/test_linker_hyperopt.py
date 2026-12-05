"""Unit and safety-rail tests for guarded incremental linker hyperopt and cutoff binding."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hyperopt.pyll import stochastic

from s2and.incremental_linking.features import promoted_linker_feature_columns
from s2and.incremental_linking.logistic_gate import load_logistic_gate_config
from s2and.incremental_linking_training.gate import cutoff_gate_config
from s2and.incremental_linking_training.ranker import (
    _build_classic_classifier,
    canonical_linker_params_digest,
    validate_linker_fast_plan_budgets,
)
from s2and.incremental_linking_training.tune import (
    CANDIDATE_RECALIBRATION_STATUS,
    LinkerFitPool,
    _fit_with_tree_iterations,
    assign_balanced_family_folds,
    default_linker_search_space,
    evaluate_oof_linker_predictions,
    evaluate_replacement_gate,
    match_strict_cutoff,
    partition_distinctness,
    resolve_prefix_checkpoints,
    tune_linker_ranker,
)
from scripts.linker import train_linker_and_finalize

pytestmark = pytest.mark.tooling


def test_default_linker_search_space_bounds_and_checkpoints() -> None:
    space = default_linker_search_space()
    rng = np.random.default_rng(7)
    samples = [stochastic.sample(space, rng=rng) for _ in range(400)]
    assert 8 <= min(p["num_leaves"] for p in samples) <= 9
    assert 100 < max(p["num_leaves"] for p in samples) <= 128
    assert all(0.015 <= p["learning_rate"] <= 0.15 for p in samples)
    assert all(0.30 <= p["colsample_bytree"] <= 1.0 for p in samples)
    assert all(0.45 <= p["subsample"] <= 1.0 for p in samples)
    assert all(50 <= p["min_child_samples"] <= 1500 for p in samples)
    assert all(0.001 <= p["min_child_weight"] <= 10.0 for p in samples)
    assert all(0.001 <= p["min_split_gain"] <= 1.0 for p in samples)
    assert all(1e-4 <= p["reg_alpha"] <= 5.0 for p in samples)
    assert all(0.01 <= p["reg_lambda"] <= 100.0 for p in samples)
    assert max(p["reg_lambda"] for p in samples) > 30.0
    assert resolve_prefix_checkpoints(600)[-1] == 600
    assert resolve_prefix_checkpoints(100) == (30, 60, 90, 100)


def test_balanced_family_partitions_are_valid_and_distinct() -> None:
    rng = np.random.default_rng(11)
    counts = np.column_stack(
        [
            rng.integers(40, 200, size=25),
            rng.integers(4, 30, size=25),
            rng.integers(10, 60, size=25),
        ]
    )
    part_a, loss_a = assign_balanced_family_folds(counts, n_folds=5, seed=42)
    part_b, loss_b = assign_balanced_family_folds(counts, n_folds=5, seed=10042, previous=part_a)
    assert len(part_a) == len(part_b) == 25
    assert set(part_a) == set(part_b) == {0, 1, 2, 3, 4}
    assert loss_a >= 0.0 and loss_b >= 0.0
    overlap = partition_distinctness(part_a, part_b)
    assert overlap["adjusted_rand_index"] < 0.25
    assert overlap["family_pair_jaccard"] < 0.35

    # Equal-sized families must balance evenly (5 per fold for 25 families / 5 folds).
    equal_counts = np.tile(np.array([[100, 10, 30]]), (25, 1))
    eq_a, _ = assign_balanced_family_folds(equal_counts, n_folds=5, seed=42)
    assert sorted(np.bincount(eq_a, minlength=5).tolist()) == [5, 5, 5, 5, 5]


def test_match_strict_cutoff_handles_ties_and_matches_native_gate() -> None:
    assert match_strict_cutoff(np.array([0.1, 0.8, 0.8]), 1) == (0.8, 0)
    assert match_strict_cutoff(np.array([0.1, 0.8, 0.8]), 2) == (0.1, 2)
    assert match_strict_cutoff(np.array([0.0, 0.0, 0.3]), 3) == (0.0, 1)

    probs = np.array([0.12, 0.45, 0.45, 0.72, 0.88, 0.95])
    t_full, count_full = match_strict_cutoff(probs, 3)
    t_init, count_init = match_strict_cutoff(probs, 2)
    assert (count_full, count_init) == (3, 2)
    gate = load_logistic_gate_config(cutoff_gate_config(t_full, t_init))
    full_matrix = np.column_stack((probs, np.zeros_like(probs)))
    init_matrix = np.column_stack((probs, np.ones_like(probs)))
    np.testing.assert_array_equal(gate.predict_link(full_matrix), probs > t_full)
    np.testing.assert_array_equal(gate.predict_link(init_matrix), probs > t_init)


def test_bagging_seed_pinned_and_canonical_params_digest() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(120, 4)).astype(np.float32)
    y = (X[:, 0] - 0.4 * X[:, 1] > 0).astype(np.int8)
    params = {"n_estimators": 8, "num_leaves": 8, "subsample": 0.6, "subsample_freq": 1, "min_child_samples": 10}
    c1 = _build_classic_classifier(params, n_jobs=1, random_state=13)
    c2 = _build_classic_classifier(params, n_jobs=1, random_state=13)
    assert c1.get_params()["bagging_seed"] == 13
    c1.fit(X, y)
    c2.fit(X, y)
    np.testing.assert_array_equal(c1.predict_proba(X), c2.predict_proba(X))

    features = ["f0", "f1", "f2", "f3"]
    d_int = canonical_linker_params_digest({"num_leaves": 64, "n_estimators": 150}, features=features)
    d_float = canonical_linker_params_digest({"num_leaves": 64.0, "n_estimators": 150.0}, features=features)
    d_diff = canonical_linker_params_digest({"num_leaves": 32, "n_estimators": 150}, features=features)
    assert d_int == d_float
    assert d_int != d_diff


def test_validate_linker_fast_plan_budgets_rejects_overflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "s2and.incremental_linking_training.ranker._fitted_forest_stats", lambda _m: (20, 400, 32, 500, 100)
    )
    stats = validate_linker_fast_plan_budgets(object(), min_trees=16, min_max_leaves=8)
    assert stats["num_trees"] == 20

    monkeypatch.setattr(
        "s2and.incremental_linking_training.ranker._fitted_forest_stats", lambda _m: (30, 60, 2, 30, 10)
    )
    with pytest.raises(ValueError, match="below required minimum 8"):
        validate_linker_fast_plan_budgets(object(), min_trees=16, min_max_leaves=8)

    monkeypatch.setattr(
        "s2and.incremental_linking_training.ranker._fitted_forest_stats", lambda _m: (20, 400, 32, 500, 256)
    )
    with pytest.raises(ValueError, match="max_thresholds_per_feature"):
        validate_linker_fast_plan_budgets(object())

    monkeypatch.setattr(
        "s2and.incremental_linking_training.ranker._fitted_forest_stats", lambda _m: (20, 400, 32, 8193, 100)
    )
    with pytest.raises(ValueError, match="distinct_thresholds"):
        validate_linker_fast_plan_budgets(object())

    monkeypatch.setattr(
        "s2and.incremental_linking_training.ranker._fitted_forest_stats", lambda _m: (None, None, None, None, None)
    )
    with pytest.raises(ValueError, match="Unable to inspect"):
        validate_linker_fast_plan_budgets(object())


def _synthetic_fit_pool(
    n_families: int = 10, queries_per_family: int = 12, k: int = 4
) -> tuple[pd.DataFrame, list[str]]:
    rng = np.random.default_rng(19)
    features = [f"f{i}" for i in range(6)]
    rows: list[dict[str, Any]] = []
    for fam_idx in range(n_families):
        block = f"a fam{fam_idx:02d}"
        for q_idx in range(queries_per_family):
            qid = f"q_{fam_idx}_{q_idx}"
            is_init = q_idx % 4 == 0
            is_wah = q_idx % 3 == 0
            is_safe = not is_wah
            pos_rank = 1 + (q_idx % k) if is_safe else -1
            for rank in range(1, k + 1):
                is_pos = rank == pos_rank
                feat_vals = rng.normal(loc=1.2 if is_pos else -0.4, scale=0.8, size=len(features))
                row: dict[str, Any] = {
                    "query_group_id": qid,
                    "retrieval_rank": rank,
                    "candidate_component_key": f"c_{fam_idx}_{q_idx}_{rank}",
                    "label": 1 if is_pos else 0,
                    "candidate_gold_scored": True,
                    "dataset": block,
                    "query_view": "initial_only" if is_init else "full",
                    "whole_author_holdout": is_wah,
                    "gold_safe_target": is_safe,
                }
                for name, val in zip(features, feat_vals, strict=True):
                    row[name] = float(val)
                rows.append(row)
    return pd.DataFrame(rows), features


def test_fit_with_tree_iterations_overrides_recipe_seeds() -> None:
    df, features = _synthetic_fit_pool()
    pool = LinkerFitPool.from_dataframe(df, features)
    train_rows = np.arange(len(df))
    clean_params = {
        "num_leaves": 8,
        "subsample": 0.6,
        "subsample_freq": 1,
        "colsample_bytree": 0.6,
        "min_child_samples": 10,
    }
    seeded_params = {
        **clean_params,
        "random_state": 31,
        "seed": 32,
        "bagging_seed": 33,
        "feature_fraction_seed": 34,
        "data_random_seed": 35,
    }

    predictions = []
    for seed in (13, 101):
        clean, _ = _fit_with_tree_iterations(pool, train_rows, clean_params, n_estimators=8, seed=seed, n_jobs=1)
        seeded, _ = _fit_with_tree_iterations(pool, train_rows, seeded_params, n_estimators=8, seed=seed, n_jobs=1)
        predicted = np.asarray(seeded.predict(pool.matrix, num_threads=1))
        np.testing.assert_array_equal(predicted, clean.predict(pool.matrix, num_threads=1))
        assert seeded.params == clean.params
        predictions.append(predicted)

    assert not np.array_equal(predictions[0], predictions[1])


def test_linker_fit_pool_drops_unlabeled_singleton_orcid_before_weighting() -> None:
    df, features = _synthetic_fit_pool(n_families=1, queries_per_family=2, k=3)
    df["supervision_type"] = "gold"
    df.loc[[2, 3, 4, 5], "supervision_type"] = "unlabeled_singleton_orcid"

    pool = LinkerFitPool.from_dataframe(df, features)

    assert pool.n_queries == 1
    assert pool.component_keys == ("c_0_0_1", "c_0_0_2")
    np.testing.assert_array_equal(pool.query_index_per_row, [0, 0])
    np.testing.assert_array_equal(pool.sample_weight, [0.5, 0.5])
    np.testing.assert_array_equal(pool.family_balance[:, 0], [1])


def test_evaluate_replacement_gate_blocks_minus2pp_regression_and_accepts_clean_winner() -> None:
    df, features = _synthetic_fit_pool(n_families=12, queries_per_family=20, k=4)
    pool = LinkerFitPool.from_dataframe(df, features, retrieval_top_k=4)
    rng = np.random.default_rng(5)

    # Incumbent probabilities: moderately noisy separation.
    base = np.where(pool.labels == 1, 0.78, 0.28) + rng.normal(0.0, 0.22, size=len(pool.labels))
    inc_probs = np.clip(base, 0.01, 0.99)
    inc_eval = evaluate_oof_linker_predictions(pool, inc_probs, archived_cutoffs=(0.60, 0.55))

    # Clean challenger: strictly stronger separation everywhere -> passes every gate.
    clean = np.where(pool.labels == 1, 0.92, 0.14) + rng.normal(0.0, 0.10, size=len(pool.labels))
    clean_probs = np.clip(clean, 0.01, 0.99)
    clean_eval = evaluate_oof_linker_predictions(
        pool, clean_probs, archived_cutoffs=(0.60, 0.55), target_link_counts=inc_eval["archived_links"]
    )
    gate_pass = evaluate_replacement_gate(
        candidate_seeds=[clean_eval] * 5,
        incumbent_seeds=[inc_eval] * 5,
        pool=pool,
        fastplan_eligible=True,
        prefix_refit_parity=True,
        bootstrap_draws=500,
    )
    assert gate_pass["passed"] is True

    # Inject a systematic -2 pp WAH regression into clean_eval across every family -> must fail!
    regressed = json.loads(json.dumps(clean_eval))
    regressed["operating_points"]["-2"]["full_name"]["family_wah"] = [
        val + 3 for val in inc_eval["operating_points"]["-2"]["full_name"]["family_wah"]
    ]
    gate_fail = evaluate_replacement_gate(
        candidate_seeds=[regressed] * 5,
        incumbent_seeds=[inc_eval] * 5,
        pool=pool,
        fastplan_eligible=True,
        prefix_refit_parity=True,
        bootstrap_draws=500,
    )
    assert gate_fail["passed"] is False
    assert gate_fail["checks"]["minus2_wah_full_name_ci_ok"] is False

    # Tied challenger that cannot match 0 pp link count (exact_count_match=False) -> must fail!
    tied = json.loads(json.dumps(clean_eval))
    tied["operating_points"]["0"]["full_name"]["exact_count_match"] = False
    gate_tied = evaluate_replacement_gate(
        candidate_seeds=[tied] * 5,
        incumbent_seeds=[inc_eval] * 5,
        pool=pool,
        fastplan_eligible=True,
        prefix_refit_parity=True,
        bootstrap_draws=500,
    )
    assert gate_tied["passed"] is False
    assert gate_tied["checks"]["exact_count_match_full_name"] is False


def test_tune_linker_ranker_end_to_end_synthetic_and_fallback_preserves_recalibration() -> None:
    df, features = _synthetic_fit_pool(n_families=9, queries_per_family=10, k=4)
    incumbent = {"n_estimators": 10, "num_leaves": 8, "learning_rate": 0.05, "min_child_samples": 10}
    # Fewer than min_confirm_seeds rejected.
    with pytest.raises(ValueError, match="at least 3 distinct integers"):
        tune_linker_ranker(
            df,
            feature_columns=features,
            incumbent_params=incumbent,
            n_iter=1,
            max_trees=8,
            confirm_seeds=(13,),
            n_folds=3,
            n_jobs=1,
            retrieval_top_k=4,
        )

    # Re-tuning from an uncalibrated candidate target with incumbent fallback MUST preserve
    # cutoffs_recalibration_required=True and incumbent_primary_seed=13!
    target, report, provisional = tune_linker_ranker(
        df,
        feature_columns=features,
        incumbent_params=incumbent,
        archived_cutoffs=(0.60, 0.55),
        n_iter=1,
        max_trees=16,
        prefix_checkpoints=(8, 16),
        confirm_seeds=(29, 47, 71),
        confirm_top_k=1,
        n_folds=3,
        n_jobs=1,
        retrieval_top_k=4,
        bootstrap_draws=200,
        min_trees_for_fastplan=100,  # forces fallback to incumbent
        min_max_leaves_for_fastplan=2,
        search_space={"num_leaves": 8, "learning_rate": 0.1, "min_child_samples": 10, "subsample": 0.8},
        pairwise_bundle_binding_digest="a" * 64,
        fit_pool_task_content_sha256="b" * 64,
        incumbent_requires_recalibration=True,
        incumbent_primary_seed=13,
    )
    assert target["metrics"] == {}
    assert target["features"] == features
    assert provisional["status"] == "provisional"
    assert target["tuning_metadata"]["params_digest"] == provisional["params_digest"]
    assert target["tuning_metadata"]["replaced_incumbent"] is False
    assert target["status"] == CANDIDATE_RECALIBRATION_STATUS
    assert target["tuning_metadata"]["cutoffs_recalibration_required"] is True
    assert target["tuning_metadata"]["primary_seed"] == 13
    assert report["partitions"]["n_families"] == 9
    assert len(report["finalists"]) == 1


def test_cutoff_calibration_binding_safety_rail(tmp_path: Path) -> None:
    features = list(promoted_linker_feature_columns())
    params = {"n_estimators": 150, "num_leaves": 64, "learning_rate": 0.03, "subsample": 0.6, "subsample_freq": 1}
    pw_digest = "c" * 64
    manifest_sha = "d" * 64
    digest = canonical_linker_params_digest(
        params,
        features=features,
        pairwise_bundle_binding_digest=pw_digest,
        fit_pool_task_content_sha256=manifest_sha,
    )
    candidate_target = {
        "feature_count": len(features),
        "features": features,
        "metrics": {},
        "params": params,
        "status": CANDIDATE_RECALIBRATION_STATUS,
        "variant": "tuned_linker_search_1",
        "tuning_metadata": {
            "cutoffs_recalibration_required": True,
            "params_digest": digest,
            "primary_seed": 13,
        },
    }

    # 1. Missing calibration JSON -> refused!
    with pytest.raises(ValueError, match="requires calibrated cutoffs"):
        train_linker_and_finalize._validate_cutoff_calibration_binding(
            candidate_target,
            gate_cutoffs=(0.91, 0.81),
            calibration_path=None,
            pairwise_bundle_binding_digest=pw_digest,
            fit_pool_task_content_sha256=manifest_sha,
        )

    # 2. Provisional cutoffs JSON -> refused!
    prov_path = tmp_path / "provisional.json"
    prov_path.write_text(
        json.dumps({"status": "provisional", "t_full": 0.91, "t_init": 0.81, "params_digest": digest}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="status='calibrated'"):
        train_linker_and_finalize._validate_cutoff_calibration_binding(
            candidate_target,
            gate_cutoffs=(0.91, 0.81),
            calibration_path=prov_path,
            pairwise_bundle_binding_digest=pw_digest,
            fit_pool_task_content_sha256=manifest_sha,
        )

    # 3. Stale params_digest -> refused!
    stale_path = tmp_path / "stale.json"
    stale_path.write_text(
        json.dumps({"status": "calibrated", "t_full": 0.91, "t_init": 0.81, "params_digest": "0" * 64}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="params_digest mismatch"):
        train_linker_and_finalize._validate_cutoff_calibration_binding(
            candidate_target,
            gate_cutoffs=(0.91, 0.81),
            calibration_path=stale_path,
            pairwise_bundle_binding_digest=pw_digest,
            fit_pool_task_content_sha256=manifest_sha,
        )

    # 4. Cutoff value mismatch vs --gate-cutoffs (including sub-1e-12 drift) -> refused!
    good_path = tmp_path / "calibrated.json"
    good_path.write_text(
        json.dumps(
            {
                "status": "calibrated",
                "t_full": 0.5,
                "t_init": 0.81,
                "params_digest": digest,
                "booster_sha256": "e" * 64,
                "pairwise_bundle_binding_digest": pw_digest,
                "fit_pool_task_content_sha256": manifest_sha,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="does not match --cutoff-calibration-json"):
        train_linker_and_finalize._validate_cutoff_calibration_binding(
            candidate_target,
            gate_cutoffs=(0.4999999999995, 0.81),
            calibration_path=good_path,
            pairwise_bundle_binding_digest=pw_digest,
            fit_pool_task_content_sha256=manifest_sha,
        )

    # 5. Tampered params against recorded tuning_metadata.params_digest -> refused!
    tampered = json.loads(json.dumps(candidate_target))
    tampered["params"]["num_leaves"] = 32
    with pytest.raises(ValueError, match=r"tuning_metadata\.params_digest"):
        train_linker_and_finalize._validate_cutoff_calibration_binding(
            tampered,
            gate_cutoffs=(0.5, 0.81),
            calibration_path=good_path,
            pairwise_bundle_binding_digest=pw_digest,
            fit_pool_task_content_sha256=manifest_sha,
        )

    # 6. Matching calibrated JSON -> accepted!
    bound, resolved_digest, is_prov = train_linker_and_finalize._validate_cutoff_calibration_binding(
        candidate_target,
        gate_cutoffs=(0.5, 0.81),
        calibration_path=good_path,
        pairwise_bundle_binding_digest=pw_digest,
        fit_pool_task_content_sha256=manifest_sha,
    )
    assert bound is not None and bound["status"] == "calibrated"
    assert resolved_digest == digest
    assert is_prov is False

    # 7. --allow-provisional-cutoffs builds a non-publishable provisional bundle (no deadlock!)
    prov_bound, _, prov_flag = train_linker_and_finalize._validate_cutoff_calibration_binding(
        candidate_target,
        gate_cutoffs=(0.91, 0.81),
        calibration_path=None,
        pairwise_bundle_binding_digest=pw_digest,
        fit_pool_task_content_sha256=manifest_sha,
        allow_provisional_cutoffs=True,
    )
    assert prov_bound is None and prov_flag is True

    # 8. write_release_bundles refuses to publish a model carrying PROVISIONAL_CUTOFFS_DO_NOT_SHIP.json!
    from scripts.release.write_release_bundles import _place_model

    provisional_dir = tmp_path / "provisional_model"
    provisional_dir.mkdir()
    (provisional_dir / "PROVISIONAL_CUTOFFS_DO_NOT_SHIP.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="PROVISIONAL_CUTOFFS_DO_NOT_SHIP"):
        _place_model(provisional_dir, tmp_path / "published_model")

    # 9. Legacy production target without calibration JSON -> allowed!
    legacy = {
        "feature_count": len(features),
        "features": features,
        "metrics": {},
        "params": params,
        "status": "production",
    }
    legacy_bound, _, legacy_prov = train_linker_and_finalize._validate_cutoff_calibration_binding(
        legacy,
        gate_cutoffs=(0.868, 0.792),
        calibration_path=None,
        pairwise_bundle_binding_digest=pw_digest,
        fit_pool_task_content_sha256=manifest_sha,
    )
    assert legacy_bound is None and legacy_prov is False


def test_cli_tune_ranker_flag_exclusivity(tmp_path: Path) -> None:
    base = SimpleNamespace(
        output_dir=tmp_path / "out",
        pairwise_model_path=tmp_path / "pw",
        target_json=tmp_path / "target.json",
        name_counts_index_root=tmp_path / "nci",
        n_jobs=1,
        total_ram_bytes=1_000_000_000,
        tune_ranker=True,
        gate_cutoffs=[0.868, 0.792],
        linker_task_manifest=tmp_path / "tasks.json",
        block_role_assignments=tmp_path / "roles.json",
        max_query_groups_per_table=None,
        cutoff_calibration_json=None,
        allow_provisional_cutoffs=False,
        tune_archived_cutoffs=[0.868, 0.792],
    )
    with pytest.raises(ValueError, match="omit --gate-cutoffs"):
        train_linker_and_finalize.run(base)

    no_cutoffs_finalize = SimpleNamespace(**(vars(base) | {"tune_ranker": False, "gate_cutoffs": None}))
    with pytest.raises(ValueError, match="--gate-cutoffs is required"):
        train_linker_and_finalize.run(no_cutoffs_finalize)


def test_published_tuned_bundle_allows_public_refit_and_rejects_mismatches(tmp_path: Path) -> None:
    from s2and.incremental_linking.contracts import canonical_json_digest
    from s2and.incremental_linking_training.gate import cutoff_gate_config

    features = ["f0", "f1"]
    params = {"n_estimators": 80, "num_leaves": 16}
    pw_digest = "a" * 64
    content_sha = "b" * 64
    digest = canonical_linker_params_digest(
        params,
        features=features,
        random_state=13,
        pairwise_bundle_binding_digest=pw_digest,
        fit_pool_task_content_sha256=content_sha,
    )
    target = {
        "feature_count": len(features),
        "features": features,
        "metrics": {},
        "params": params,
        "status": CANDIDATE_RECALIBRATION_STATUS,
        "variant": "tuned_linker_search_1",
        "tuning_metadata": {
            "cutoffs_recalibration_required": True,
            "params_digest": digest,
            "primary_seed": 13,
        },
    }

    bundle = tmp_path / "published_tuned"
    (bundle / "incremental_linker").mkdir(parents=True)
    metadata_path = bundle / "incremental_linker" / "metadata.json"
    metadata_payload = {
        "target_spec_digest": canonical_json_digest(target),
        "gate_config": cutoff_gate_config(0.868, 0.792),
    }
    metadata_path.write_text(json.dumps(metadata_payload), encoding="utf-8")
    (bundle / "manifest.json").write_text(
        json.dumps({"sha256": {"incremental_linker/metadata.json": "0" * 64}}),
        encoding="utf-8",
    )

    # Matching non-provisional complete bundle accepts public refit with no receipt.
    bound, resolved, provisional = train_linker_and_finalize._validate_cutoff_calibration_binding(
        target,
        gate_cutoffs=(0.868, 0.792),
        calibration_path=None,
        pairwise_bundle_binding_digest=pw_digest,
        fit_pool_task_content_sha256=content_sha,
        source_bundle_dir=bundle,
    )
    assert bound is None and resolved == digest and provisional is False

    # Mismatched cutoffs fail.
    with pytest.raises(ValueError, match="--cutoff-calibration-json"):
        train_linker_and_finalize._validate_cutoff_calibration_binding(
            target,
            gate_cutoffs=(0.90, 0.792),
            calibration_path=None,
            pairwise_bundle_binding_digest=pw_digest,
            fit_pool_task_content_sha256=content_sha,
            source_bundle_dir=bundle,
        )

    # Spoofed training_summary with wrong weights/bias fails full gate_config check.
    spoofed = cutoff_gate_config(0.10, 0.10)
    spoofed["training_summary"] = {"t_full": 0.868, "t_init": 0.792}
    metadata_path.write_text(
        json.dumps({"target_spec_digest": canonical_json_digest(target), "gate_config": spoofed}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="--cutoff-calibration-json"):
        train_linker_and_finalize._validate_cutoff_calibration_binding(
            target,
            gate_cutoffs=(0.868, 0.792),
            calibration_path=None,
            pairwise_bundle_binding_digest=pw_digest,
            fit_pool_task_content_sha256=content_sha,
            source_bundle_dir=bundle,
        )

    # Restore valid gate_config, then add provisional marker -> rejected.
    metadata_path.write_text(json.dumps(metadata_payload), encoding="utf-8")
    (bundle / train_linker_and_finalize.PROVISIONAL_CUTOFFS_MARKER).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="--cutoff-calibration-json"):
        train_linker_and_finalize._validate_cutoff_calibration_binding(
            target,
            gate_cutoffs=(0.868, 0.792),
            calibration_path=None,
            pairwise_bundle_binding_digest=pw_digest,
            fit_pool_task_content_sha256=content_sha,
            source_bundle_dir=bundle,
        )


def test_evaluate_oof_respects_serving_disallow_veto_and_clamps_targets() -> None:
    df, features = _synthetic_fit_pool(n_families=1, queries_per_family=2, k=2)
    df["query_view"] = "full_name"
    df["whole_author_holdout"] = False
    df["gold_safe_target"] = True
    df["label"] = [1, 0, 1, 0]
    df["candidate_gold_scored"] = True
    # Query 0: both candidates vetoed (including its positive). Query 1: unvetoed positive.
    df["constraint_disallow_vetoed"] = [True, True, False, False]
    pool = LinkerFitPool.from_dataframe(df, features)

    assert pool.query_has_retrieved_positive.tolist() == [False, True]
    probs = np.array([0.99, 0.95, 0.90, 0.10], dtype=np.float64)
    ev = evaluate_oof_linker_predictions(pool, probs, archived_cutoffs=(0.80, 0.80), offsets_pp=(0, 50))
    # Query 0 is ALL_VETOED so serving abstains despite 0.99 probability.
    assert ev["archived_links"]["full_name"] == 1
    assert ev["retrieved_positive_queries"] == 1
    assert ev["verified_top1_hits"] == 1
    assert ev["operating_points"]["0"]["full_name"]["links"] == 1
    # +50 pp target clamps to the 1 gate-eligible query, not 2 total queries.
    assert ev["operating_points"]["50"]["full_name"]["target_links"] == 1.0
    assert ev["operating_points"]["50"]["full_name"]["links"] == 1


def test_replacement_gate_applies_bonferroni_to_top1_lower_bound() -> None:
    df, features = _synthetic_fit_pool(n_families=6, queries_per_family=10, k=3)
    pool = LinkerFitPool.from_dataframe(df, features)
    probs = np.where(pool.labels == 1, 0.85, 0.15)
    ev = evaluate_oof_linker_predictions(pool, probs, archived_cutoffs=(0.5, 0.5))
    gate_one = evaluate_replacement_gate(
        candidate_seeds=[ev, ev, ev],
        incumbent_seeds=[ev, ev, ev],
        pool=pool,
        fastplan_eligible=True,
        prefix_refit_parity=True,
        bootstrap_draws=200,
        n_finalists=1,
    )
    gate_six = evaluate_replacement_gate(
        candidate_seeds=[ev, ev, ev],
        incumbent_seeds=[ev, ev, ev],
        pool=pool,
        fastplan_eligible=True,
        prefix_refit_parity=True,
        bootstrap_draws=200,
        n_finalists=6,
    )
    assert gate_one["diagnostics"]["top1_bootstrap"]["lower_quantile"] == pytest.approx(0.025)
    assert gate_six["diagnostics"]["top1_bootstrap"]["lower_quantile"] == pytest.approx(0.025 / 6)


def test_classic_classifier_strips_all_thread_aliases_and_pool_rejects_fractional_rank() -> None:
    from s2and.incremental_linking_training.ranker import _build_classic_classifier

    aliased = {
        "n_estimators": 10,
        "num_leaves": 8,
        "num_threads": 16,
        "num_thread": 16,
        "nthread": 16,
        "nthreads": 16,
        "verbose": 2,
    }
    clean = {"n_estimators": 10, "num_leaves": 8}
    assert canonical_linker_params_digest(aliased, features=["f0"]) == canonical_linker_params_digest(
        clean, features=["f0"]
    )
    clf = _build_classic_classifier(aliased, n_jobs=2, random_state=13)
    params = clf.get_params()
    assert params["n_jobs"] == 2
    for alias in ("num_threads", "num_thread", "nthread", "nthreads", "verbose"):
        assert alias not in params

    df, features = _synthetic_fit_pool(n_families=1, queries_per_family=2, k=2)
    df["retrieval_rank"] = df["retrieval_rank"].astype(float) + 0.5
    with pytest.raises(ValueError, match="positive integers"):
        LinkerFitPool.from_dataframe(df, features)
