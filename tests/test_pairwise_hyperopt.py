"""Exercise bounded prefix search and finalist confirmation on small LightGBM fits."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from hyperopt import hp
from hyperopt.pyll import stochastic
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression

from s2and.model_pairwise import (
    DEFAULT_PAIRWISE_SEARCH_MAX_LEAVES,
    PairwiseModeler,
    _fitted_forest_stats,
    _prefix_probabilities,
    confirm_pairwise_candidates,
    validation_macro_log_loss,
    validation_roc_auc_scores,
)
from scripts.pairwise import train_pairwise


@pytest.fixture
def splits() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(9)
    X = rng.normal(size=(750, 6))
    y = (X[:, 0] - 0.6 * X[:, 1] + X[:, 2] * X[:, 3] + 0.55 * rng.normal(size=len(X)) > 0).astype(int)
    return X[:500], y[:500], X[500:], y[500:], np.repeat(["large", "small"], [150, 100])


@pytest.mark.parametrize(
    ("checkpoints", "expected"), [(1, [19]), (6, [4, 7, 10, 13, 16, 19]), (40, list(range(1, 20)))]
)
def test_accumulated_prefix_probabilities_match_direct_predictions(
    splits: tuple[np.ndarray, ...], checkpoints: int, expected: list[int]
) -> None:
    X_train, y_train, X_val, y_val, groups = splits
    clf = LGBMClassifier(n_estimators=19, n_jobs=1, verbose=-1, sigmoid=1.3).fit(X_train, y_train)
    booster = clf.booster_
    prefixes = list(_prefix_probabilities(booster, X_val, checkpoints=checkpoints, n_jobs=1))
    assert [end for end, _ in prefixes] == expected
    for end, probabilities in prefixes:
        direct = booster.predict(X_val, num_iteration=end, num_threads=1)
        np.testing.assert_allclose(probabilities, direct, rtol=1e-13, atol=1e-15)
        assert validation_roc_auc_scores(y_val, probabilities, groups) == validation_roc_auc_scores(
            y_val, direct, groups
        )


def test_prefix_search_handles_a_stalled_fit(splits: tuple[np.ndarray, ...]) -> None:
    X_train, y_train, X_val, y_val, groups = splits
    model = PairwiseModeler(search_space={"min_child_samples": len(X_train)}, max_trees=25, n_iter=1, n_jobs=1)
    result = model.fit(X_train, y_train, X_val, y_val, validation_groups=groups).best_trial["result"]
    assert result["fitted_num_trees"] == result["selected_n_estimators"] == 1
    assert result["hit_tree_ceiling"] is False
    assert result["selected_at_last_checkpoint"] is True
    assert result["full_fit_saturated_trees"] is False
    assert result["full_length_auc"] == result["peak_prefix_auc"] == result["selected_auc"] == 0.5
    assert _fitted_forest_stats(model.classifier) == (1, 1, 1, 0, 0)


def test_forest_thresholds_are_distinct_per_feature(
    splits: tuple[np.ndarray, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    X_train, y_train, *_ = splits
    clf = LGBMClassifier(n_estimators=2, n_jobs=1, verbose=-1).fit(X_train, y_train)

    def model_text(*, num_iteration: int) -> str:
        tree_1 = "num_leaves=4\nnum_cat=0\nsplit_feature=0 0 1\nsplit_gain=1 1 1\nthreshold=-0.0 0.0 0.0\n"
        tree_2 = "num_leaves=3\nnum_cat=0\nsplit_feature=0 1\nsplit_gain=1 1\nthreshold=3 -0.0\n"
        return tree_1 if num_iteration == 1 else tree_1 + tree_2

    monkeypatch.setattr(clf.booster_, "model_to_string", model_text)
    assert _fitted_forest_stats(clf, num_iteration=1) == (1, 4, 4, 2, 1)
    assert _fitted_forest_stats(clf) == (2, 7, 4, 3, 2)
    assert _fitted_forest_stats(object()) == (None, None, None, None, None)


def test_default_search_space_bounds() -> None:
    default_model = PairwiseModeler(monotone_constraints="1,0")
    assert default_model.max_leaves == DEFAULT_PAIRWISE_SEARCH_MAX_LEAVES == 64
    assert default_model.max_trees == 500
    assert default_model.prefix_checkpoints == 40
    assert default_model.confirm_top_k == 8

    model = PairwiseModeler(monotone_constraints="1,0", max_trees=12, max_leaves=64)
    space = model.search_space
    assert space.keys().isdisjoint({"n_estimators", "max_depth", "subsample"})
    params = model.estimator.get_params()
    assert (params["n_estimators"], params["max_depth"], params["tree_learner"]) == (100, -1, "data")
    rng = np.random.default_rng(1)
    samples = [stochastic.sample(space, rng=rng) for _ in range(400)]
    assert min(p["num_leaves"] for p in samples) == 8
    assert max(p["num_leaves"] for p in samples) == 64
    assert all(0.02 <= p["learning_rate"] <= 0.25 for p in samples)
    assert all(0.2 <= p["colsample_bytree"] <= 1.0 for p in samples)
    assert min(p["colsample_bytree"] for p in samples) < 0.3
    assert all(10 <= p["min_child_samples"] <= 8104 for p in samples)
    assert min(p["min_child_samples"] for p in samples) < 20
    assert all(1e-6 <= p["reg_alpha"] <= 30.0 and 1e-6 <= p["reg_lambda"] <= 30.0 for p in samples)
    assert max(p["reg_alpha"] for p in samples) > 10.0
    assert max(p["reg_lambda"] for p in samples) > 10.0
    assert all(0 <= p["monotone_penalty"] <= 5 and 1e-3 <= p["min_child_weight"] <= 150 for p in samples)
    small_space = PairwiseModeler(max_leaves=4).search_space
    assert stochastic.sample(small_space["num_leaves"], rng=rng) == 4


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("max_trees", 0),
        ("max_trees", True),
        ("prefix_checkpoints", 2.5),
        ("prefix_checkpoints", 0),
        ("confirm_seeds", (42, 42)),
        ("confirm_seeds", (True,)),
        ("confirm_seeds", ()),
        ("confirm_top_k", 0),
        ("search_seed", -1),
    ],
)
def test_search_settings_are_validated(key: str, value: Any) -> None:
    with pytest.raises(ValueError, match=key):
        PairwiseModeler(**{key: value})


def test_search_seed_varies_startup_trials_without_changing_the_fit_seed(splits: tuple[np.ndarray, ...]) -> None:
    X_train, y_train, X_val, y_val, _ = splits
    starts = []
    for seed in (None, 42, 1042):
        model = PairwiseModeler(
            search_space={"colsample_bytree": hp.uniform("colsample_bytree", 0.5, 1.0)},
            search_seed=seed,
            max_trees=4,
            n_iter=2,
            n_jobs=1,
        )
        trials = model.fit(X_train, y_train, X_val, y_val)
        starts.append([trial["misc"]["vals"]["colsample_bytree"][0] for trial in trials.trials])
        assert model.classifier.get_params()["random_state"] == 42
    assert starts[0] == starts[1] != starts[2]


def test_explicit_tree_count_keeps_legacy_pooled_search(splits: tuple[np.ndarray, ...]) -> None:
    X_train, y_train, X_val, y_val, _ = splits
    space = {"n_estimators": hp.choice("n_estimators", [7]), "max_depth": 2}
    estimator = LGBMClassifier(n_estimators=12, max_depth=3, n_jobs=1, verbose=-1)
    model = PairwiseModeler(estimator=estimator, search_space=space, max_trees=1, n_iter=1, n_jobs=1)
    assert model.estimator.get_params() == estimator.get_params()
    trials = model.fit(X_train, y_train, X_val, y_val)
    result = trials.best_trial["result"]
    auc, by_dataset = validation_roc_auc_scores(y_val, model.predict_proba(X_val)[:, 1], None)
    assert not by_dataset
    assert result == {"loss": -auc, "status": "ok", "num_trees": 7, "total_leaves": model.fitted_total_leaves}
    assert model.best_params == {"n_estimators": 7, "max_depth": 2}


def test_confirmation_deduplicates_trials_before_applying_top_k(splits: tuple[np.ndarray, ...]) -> None:
    X_train, y_train, X_val, y_val, groups = splits
    model = PairwiseModeler(
        search_space={"learning_rate": hp.choice("learning_rate", [0.1, 0.2, 0.3])},
        max_trees=6,
        n_iter=10,
        n_jobs=1,
        confirm_seeds=(42, 101),
        confirm_top_k=2,
    )
    trials = model.fit(X_train, y_train, X_val, y_val, validation_groups=groups)
    assert model.confirmation_summary is not None
    candidates = model.confirmation_summary["candidates"]
    expected = []
    for result in sorted(trials.results, key=lambda result: result["loss"]):
        if result["params"] not in expected:
            expected.append(result["params"])
    assert len(trials.results) > len(expected) > len(candidates) == 2
    assert [candidate["params"] for candidate in candidates.values()] == expected[:2]
    assert model.confirmation_summary["trial_ceiling_stats"]["total_trials"] == 10
    assert model.estimator is model.classifier


def test_skipped_rounds_reproduce_exact_prefix_trees_and_predictions(splits: tuple[np.ndarray, ...]) -> None:
    X_train, y_train, X_val, y_val, groups = splits
    names = [f"f{i}" for i in range(X_train.shape[1])]
    # Subsampling features with a high min_split_gain causes LightGBM to skip rounds
    # and resume adding trees on later rounds, so boosting rounds > realized trees.
    params = {
        "learning_rate": 0.15,
        "num_leaves": 8,
        "colsample_bytree": 0.34,
        "min_child_samples": 12,
        "min_split_gain": 3.0,
    }
    full = LGBMClassifier(
        objective="binary",
        metric="auc",
        n_jobs=1,
        verbose=-1,
        tree_learner="data",
        random_state=42,
        n_estimators=200,
        **params,
    ).fit(X_train, y_train)
    full_trees = int(full.booster_.num_trees())
    assert 5 <= full_trees < 200

    model = PairwiseModeler(
        search_space=params,
        max_trees=200,
        n_iter=1,
        n_jobs=1,
        random_state=42,
        confirm_seeds=(42, 101),
    )
    trials = model.fit(X_train, y_train, X_val, y_val, feature_names=names, validation_groups=groups)
    result = trials.best_trial["result"]
    selected_trees = result["selected_num_trees"]
    selected_rounds = result["selected_n_estimators"]
    assert selected_rounds > selected_trees
    assert model.fitted_num_trees == selected_trees
    assert model.classifier.booster_.feature_name() == names

    expected_probs = full.booster_.predict(X_val, num_iteration=selected_trees, num_threads=1)
    actual_probs = model.predict_proba(X_val)[:, 1]
    np.testing.assert_allclose(actual_probs, expected_probs, rtol=1e-13, atol=1e-15)
    assert validation_roc_auc_scores(y_val, actual_probs, groups)[0] == pytest.approx(
        result["selected_auc"], abs=1e-12, rel=0
    )


def test_extra_candidate_fits_with_default_tree_count(splits: tuple[np.ndarray, ...]) -> None:
    X_train, y_train, X_val, y_val, groups = splits
    model = PairwiseModeler(max_trees=20, n_iter=1, n_jobs=1)
    model.search_space = {"min_child_samples": len(X_train)}
    model.fit(
        X_train,
        y_train,
        X_val,
        y_val,
        validation_groups=groups,
        extra_candidates={"incumbent": {"num_leaves": 8, "min_child_samples": 10}},
    )
    assert model.confirmation_summary is not None
    assert model.confirmation_summary["candidates"]["incumbent"]["seeds"][0]["num_trees"] == 100


@pytest.mark.parametrize("use_incumbent", [False, True], ids=["search", "incumbent"])
def test_search_to_fixed_round_trip_preserves_nondefault_seed(
    splits: tuple[np.ndarray, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_incumbent: bool
) -> None:
    from tests.helpers import pairwise_training_args as _args

    X_train, y_train, X_val, y_val, groups = splits
    arrays: dict[str, Path] = {}
    for key, values in (("X_train", X_train), ("y_train", y_train), ("X_val", X_val), ("y_val", y_val)):
        arrays[key] = tmp_path / f"{key}.npy"
        np.save(arrays[key], values)
    names = [f"f{i}" for i in range(X_train.shape[1])]

    args = _args(tmp_path, n_iter=2, n_jobs=1, max_trees=15, confirm_seeds=(101, 202), confirm_top_k=1)
    incumbent_recipe = {"num_leaves": 8, "n_estimators": 6, "min_child_samples": 10}
    constraints = "1,0,0,0,0,0" if use_incumbent else None
    if use_incumbent:

        def stalled_search(**kwargs: Any) -> PairwiseModeler:
            # Make the finalist constant so confirmation selects the incumbent.
            model = PairwiseModeler(**kwargs)
            model.search_space = {"min_child_samples": len(X_train)}
            return model

        monkeypatch.setattr(train_pairwise, "PairwiseModeler", stalled_search)
    searched, _, _ = train_pairwise._fit_pairwise_model(
        args,
        arrays,
        feature_prefix="",
        monotone_constraints=constraints,
        feature_names=names,
        validation_groups=groups,
        incumbent=incumbent_recipe if use_incumbent else None,
    )
    assert searched.best_params is not None
    assert searched.best_params["random_state"] == 101
    if use_incumbent:
        assert searched.confirmation_summary is not None
        assert searched.confirmation_summary["selected_candidate"] == "incumbent"
        assert searched.best_params == incumbent_recipe | {"random_state": args.confirm_seeds[0]}
        monkeypatch.setattr(train_pairwise, "PairwiseModeler", PairwiseModeler)

    fixed, _, _ = train_pairwise._fit_pairwise_model(
        args,
        arrays,
        feature_prefix="",
        monotone_constraints=constraints,
        feature_names=names,
        validation_groups=groups,
        fixed=searched.best_params,
    )
    assert fixed.classifier.get_params()["random_state"] == 101
    np.testing.assert_allclose(fixed.predict_proba(X_val)[:, 1], searched.predict_proba(X_val)[:, 1], rtol=1e-13)


def test_incumbent_rejects_unrecognized_hyperparameter_keys(tmp_path: Path) -> None:
    bad = tmp_path / "bad_incumbent.json"
    bad.write_text('{"main": {"num_leaves": 16, "scale_pos_weight": 2.0}}', encoding="utf-8")
    with pytest.raises(SystemExit, match="unrecognized LightGBM keys"):
        train_pairwise._load_incumbent_parameters(bad)


def test_confirmation_picks_highest_mean_even_when_losing_seed_zero(
    splits: tuple[np.ndarray, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    X_train, y_train, X_val, y_val, groups = splits
    high_scores = y_val.astype(np.float64)
    mid_scores = np.where(y_val == 1, 0.7, 0.3)
    mid_scores[0] = 1.0 - mid_scores[0]
    low_scores = 1.0 - high_scores

    def fake_predict(estimator: LGBMClassifier, _features: Any) -> np.ndarray:
        is_b = estimator.get_params()["num_leaves"] == 10
        seed = estimator.get_params()["random_state"]
        if is_b:
            scores = mid_scores if seed == 101 else high_scores
        else:
            scores = high_scores if seed == 101 else low_scores
        return np.column_stack((1.0 - scores, scores))

    monkeypatch.setattr(LGBMClassifier, "predict_proba", fake_predict)
    base = LGBMClassifier(objective="binary", metric="auc", n_jobs=1, verbose=-1)
    winner, summary = confirm_pairwise_candidates(
        base,
        {"cand_a": {"num_leaves": 8, "n_estimators": 3}, "cand_b": {"num_leaves": 10, "n_estimators": 3}},
        X_train,
        y_train,
        X_val,
        y_val,
        seeds=(101, 202, 303),
        n_jobs=1,
        validation_groups=groups,
    )
    assert summary["selected_candidate"] == "cand_b"
    assert (
        summary["candidates"]["cand_a"]["seeds"][0]["validation_dataset_mean_roc_auc"]
        > (summary["candidates"]["cand_b"]["seeds"][0]["validation_dataset_mean_roc_auc"])
    )
    assert winner.get_params()["num_leaves"] == 10
    assert winner.get_params()["random_state"] == 101


def test_incumbent_allowlist_strips_subordinate_seeds_and_varies_trees(splits: tuple[np.ndarray, ...]) -> None:
    X_train, y_train, X_val, y_val, groups = splits
    shipped = Path(train_pairwise.__file__).with_name("pairwise_incumbent_v14.json")
    loaded = train_pairwise._load_incumbent_parameters(shipped)["nameless"]
    for forbidden in (
        "bagging_seed",
        "data_random_seed",
        "drop_seed",
        "extra_seed",
        "feature_fraction_seed",
        "objective_seed",
        "random_state",
        "monotone_constraints",
    ):
        assert forbidden not in loaded
    scaled = {**loaded, "n_estimators": 20, "num_leaves": 8, "min_child_samples": 10, "min_split_gain": 0.0}
    base = LGBMClassifier(objective="binary", metric="auc", n_jobs=1, verbose=-1, tree_learner="data")
    clf_42, summary = confirm_pairwise_candidates(
        base,
        {"incumbent": scaled},
        X_train,
        y_train,
        X_val,
        y_val,
        seeds=(42, 101),
        n_jobs=1,
        feature_names=[f"f{i}" for i in range(X_train.shape[1])],
        validation_groups=groups,
    )
    seed_rows = summary["candidates"]["incumbent"]["seeds"]
    assert [row["seed"] for row in seed_rows] == [42, 101]
    assert seed_rows[0]["validation_dataset_mean_roc_auc"] != seed_rows[1]["validation_dataset_mean_roc_auc"]
    assert clf_42.booster_.num_trees() == seed_rows[0]["num_trees"]


def test_generic_sklearn_estimator_stays_compatible(splits: tuple[np.ndarray, ...]) -> None:
    X_train, y_train, X_val, y_val, groups = splits
    model = PairwiseModeler(
        estimator=LogisticRegression(max_iter=200),
        search_space={"C": hp.choice("C", [0.1, 1.0])},
        n_iter=2,
        n_jobs=1,
        confirm_seeds=(42, 101),
    )
    model.fit(
        X_train,
        y_train,
        X_val,
        y_val,
        feature_names=[f"f{i}" for i in range(X_train.shape[1])],
        validation_groups=groups,
    )
    assert model.classifier is not None
    assert model.confirmation_summary is None
    assert model.fitted_num_trees is None
    probs = model.predict_proba(X_val)[:, 1]
    assert probs.shape == y_val.shape and np.isfinite(probs).all()


def test_mined_validation_requires_both_classes() -> None:
    only_pos = {"b1": SimpleNamespace(fold="val", fit=[SimpleNamespace(label=1), SimpleNamespace(label=1)])}
    with pytest.raises(ValueError, match="both classes"):
        train_pairwise._require_mined_validation_classes(only_pos)  # type: ignore[arg-type]
    both = {"b1": SimpleNamespace(fold="val", fit=[SimpleNamespace(label=0), SimpleNamespace(label=1)])}
    train_pairwise._require_mined_validation_classes(both)  # type: ignore[arg-type]


def test_validation_macro_log_loss_weights_groups_equally() -> None:
    y_true = np.array([1, 0, 1, 0, 1, 0])
    probs = np.array([0.9, 0.1, 0.9, 0.1, 0.6, 0.4])
    groups = np.array(["a", "a", "a", "a", "b", "b"])
    pooled, by_group_none = validation_macro_log_loss(y_true, probs, None)
    assert by_group_none == {}
    loss_a = -np.log(0.9)
    loss_b = -np.log(0.6)
    assert pooled == pytest.approx((4 * loss_a + 2 * loss_b) / 6, abs=1e-12)
    macro, by_group = validation_macro_log_loss(y_true, probs, groups)
    assert by_group["a"] == pytest.approx(loss_a, abs=1e-12)
    assert by_group["b"] == pytest.approx(loss_b, abs=1e-12)
    assert macro == pytest.approx(0.5 * (loss_a + loss_b), abs=1e-12)


def test_incumbent_guard_blocks_noisy_seed_wins_and_bloated_forests(
    splits: tuple[np.ndarray, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    X_train, y_train, X_val, y_val, groups = splits
    seeds = (101, 202, 303, 404, 505)
    # Build deterministic probability vectors with controlled AUCs.
    base_scores = np.where(y_val == 1, 0.80, 0.20).astype(np.float64)
    # Flip a few rows so base AUC < 1.0 and deltas are clean.
    base_scores[:20] = 1.0 - base_scores[:20]
    higher_scores = base_scores.copy()
    higher_scores[:10] = np.where(y_val[:10] == 1, 0.85, 0.15)
    slightly_lower_scores = base_scores.copy()
    slightly_lower_scores[20:22] = 1.0 - slightly_lower_scores[20:22]

    def fake_predict(estimator: LGBMClassifier, _features: Any) -> np.ndarray:
        leaves = estimator.get_params()["num_leaves"]
        n_est = estimator.get_params()["n_estimators"]
        seed = estimator.get_params()["random_state"]
        if leaves == 8 and n_est == 6:
            # Incumbent
            scores = base_scores
        elif leaves == 10 and n_est == 6:
            # Noisy challenger: wins only 2/5 seeds (big wins on 2, slight losses on 3) -> positive mean, blocked!
            scores = higher_scores if seed in (101, 202) else slightly_lower_scores
        elif leaves == 12 and n_est == 10:
            # Bloated challenger: wins 5/5 seeds on AUC, but exceeds incumbent tree count -> blocked by speed guard!
            scores = higher_scores
        elif leaves == 40 and n_est == 6:
            # Lockstep challenger (>32 leaves) at same tree count as QuickScorer incumbent -> blocked by 1.6x guard!
            scores = higher_scores
        else:
            # Clean challenger: wins 5/5 seeds AND <= incumbent trees & QuickScorer leaves -> promoted!
            scores = higher_scores
        return np.column_stack((1.0 - scores, scores))

    def fake_forest_stats(estimator: Any, *, num_iteration: int = -1) -> tuple[int, int, int, int, int]:
        del num_iteration
        params = estimator.get_params()
        trees = int(params["n_estimators"])
        max_leaves = int(params["num_leaves"])
        return trees, trees * max_leaves, max_leaves, 10, 4

    monkeypatch.setattr(LGBMClassifier, "predict_proba", fake_predict)
    monkeypatch.setattr("s2and.model_pairwise._fitted_forest_stats", fake_forest_stats)
    base = LGBMClassifier(objective="binary", metric="auc", n_jobs=1, verbose=-1)

    # First run with only noisy, bloated, and lockstep challengers -> incumbent must be kept!
    winner, summary = confirm_pairwise_candidates(
        base,
        {
            "noisy": {"num_leaves": 10, "n_estimators": 6},
            "bloated": {"num_leaves": 12, "n_estimators": 10},
            "lockstep": {"num_leaves": 40, "n_estimators": 6},
            "incumbent": {"num_leaves": 8, "n_estimators": 6},
        },
        X_train,
        y_train,
        X_val,
        y_val,
        seeds=seeds,
        n_jobs=1,
        validation_groups=groups,
    )
    assert summary["selected_candidate"] == "incumbent"
    assert winner.get_params()["num_leaves"] == 8
    assert summary["candidates"]["noisy"]["mean_auc"] > summary["candidates"]["incumbent"]["mean_auc"]
    assert summary["candidates"]["noisy"]["paired_auc_wins_vs_incumbent"] == 2
    assert summary["candidates"]["noisy"]["auc_eligible_vs_incumbent"] is False
    assert summary["candidates"]["bloated"]["auc_eligible_vs_incumbent"] is True
    assert summary["candidates"]["bloated"]["speed_eligible_vs_incumbent"] is False
    assert summary["candidates"]["lockstep"]["auc_eligible_vs_incumbent"] is True
    assert summary["candidates"]["lockstep"]["speed_eligible_vs_incumbent"] is False

    # Now include a fast, consistent winner -> it must replace the incumbent!
    winner2, summary2 = confirm_pairwise_candidates(
        base,
        {
            "clean_winner": {"num_leaves": 9, "n_estimators": 5},
            "incumbent": {"num_leaves": 8, "n_estimators": 6},
        },
        X_train,
        y_train,
        X_val,
        y_val,
        seeds=seeds,
        n_jobs=1,
        validation_groups=groups,
    )
    assert summary2["selected_candidate"] == "clean_winner"
    assert winner2.get_params()["num_leaves"] == 9
    assert summary2["candidates"]["clean_winner"]["eligible_vs_incumbent"] is True


def test_pairwise_guards_fail_closed_and_protect_primary_seed_and_min_delta(
    splits: tuple[np.ndarray, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    X_train, y_train, X_val, y_val, groups = splits
    # Boundary validation on validation_macro_log_loss
    with pytest.raises(ValueError, match="binary 0/1"):
        validation_macro_log_loss(np.array([0, 2]), np.array([0.2, 0.8]), None)
    with pytest.raises(ValueError, match=r"finite probabilities in \[0, 1\]"):
        validation_macro_log_loss(np.array([0, 1]), np.array([-0.1, 0.8]), None)

    # Threshold-budget overflow (>255 per feature or >8192 total) and primary-seed Lockstep leaf jump
    # must fail closed in confirm_pairwise_candidates.
    higher_scores = np.where(y_val == 1, 0.85, 0.15).astype(np.float64)
    base_scores = np.where(y_val == 1, 0.80, 0.20).astype(np.float64)
    base_scores[:20] = 1.0 - base_scores[:20]

    def fake_predict(estimator: LGBMClassifier, _features: Any) -> np.ndarray:
        scores = base_scores if estimator.get_params()["num_leaves"] == 8 else higher_scores
        return np.column_stack((1.0 - scores, scores))

    def fake_stats(estimator: Any, *, num_iteration: int = -1) -> tuple[int, int, int, int, int]:
        del num_iteration
        params = estimator.get_params()
        leaves = int(params["num_leaves"])
        seed = int(params["random_state"])
        if leaves == 10:
            # Exceeds 255 thresholds per feature
            return 5, 50, 10, 500, 260
        if leaves == 11:
            # Exceeds 8192 total BatchPlan thresholds
            return 5, 55, 11, 9000, 100
        if leaves == 12:
            # Median leaves <= 32, but primary seed (101) crosses to 33 leaves (Lockstep)!
            return 5, 150, 33 if seed == 101 else 30, 100, 20
        if leaves == 13:
            # Primary seed is threshold-eligible, but 4 of 5 confirmation seeds overflow 8192 total thresholds!
            return 5, 65, 13, 100 if seed == 101 else 9000, 20
        return 6, 48, 30, 100, 20

    monkeypatch.setattr(LGBMClassifier, "predict_proba", fake_predict)
    monkeypatch.setattr("s2and.model_pairwise._fitted_forest_stats", fake_stats)
    base = LGBMClassifier(objective="binary", metric="auc", n_jobs=1, verbose=-1)
    _, summary = confirm_pairwise_candidates(
        base,
        {
            "bad_feat_thresh": {"num_leaves": 10, "n_estimators": 5},
            "bad_total_thresh": {"num_leaves": 11, "n_estimators": 5},
            "bad_primary_leaves": {"num_leaves": 12, "n_estimators": 5},
            "bad_median_thresh": {"num_leaves": 13, "n_estimators": 5},
            "incumbent": {"num_leaves": 8, "n_estimators": 6},
        },
        X_train,
        y_train,
        X_val,
        y_val,
        seeds=(101, 202, 303, 404, 505),
        n_jobs=1,
        validation_groups=groups,
    )
    assert summary["selected_candidate"] == "incumbent"
    assert summary["candidates"]["bad_feat_thresh"]["fast_plan_thresholds_eligible"] is False
    assert summary["candidates"]["bad_total_thresh"]["fast_plan_thresholds_eligible"] is False
    assert summary["candidates"]["bad_median_thresh"]["fast_plan_thresholds_eligible"] is False
    assert summary["candidates"]["bad_median_thresh"]["speed_eligible_vs_incumbent"] is False
    assert summary["candidates"]["bad_primary_leaves"]["median_speed_eligible_vs_incumbent"] is True
    assert summary["candidates"]["bad_primary_leaves"]["primary_speed_eligible_vs_incumbent"] is False
    assert summary["candidates"]["bad_primary_leaves"]["speed_eligible_vs_incumbent"] is False

    # Micro-epsilon AUC gain (< 1e-4) is blocked even with 5/5 wins and tiny SE.
    from s2and.model_pairwise import _paired_auc_guard

    micro = _paired_auc_guard([0.900010, 0.900011, 0.900010, 0.900011, 0.900010], [0.900000] * 5)
    assert micro["wins"] == 5 and micro["mean_delta"] > micro["paired_se"]
    assert micro["eligible"] is False
    # The floor also holds at one seed, the default confirmation budget.
    assert _paired_auc_guard([0.900050], [0.900000])["eligible"] is False
    assert _paired_auc_guard([0.900150], [0.900000])["eligible"] is True


def test_single_confirm_seed_is_honored_without_incumbent(splits: tuple[np.ndarray, ...]) -> None:
    X_train, y_train, X_val, y_val, groups = splits
    model = PairwiseModeler(
        search_space={"learning_rate": hp.choice("learning_rate", [0.1])},
        max_trees=5,
        n_iter=1,
        n_jobs=1,
        random_state=42,
        confirm_seeds=(101,),
    )
    model.fit(X_train, y_train, X_val, y_val, validation_groups=groups)
    assert model.best_params is not None
    assert model.best_params["random_state"] == 101
    assert model.classifier.get_params()["random_state"] == 101
    # One seed still refits the finalists at that seed.
    assert model.confirmation_summary is not None
    assert model.confirmation_summary["confirm_seeds"] == [101]


def test_prefix_selection_falls_back_for_iteration_aliases_and_non_additive_boosting(
    splits: tuple[np.ndarray, ...],
) -> None:
    from lightgbm import LGBMClassifier

    from s2and.model_pairwise import _supports_prefix_selection

    assert _supports_prefix_selection(LGBMClassifier(), {"learning_rate": 0.1}) is True
    assert _supports_prefix_selection(LGBMClassifier(boosting_type="goss"), {"learning_rate": 0.1}) is True
    assert _supports_prefix_selection(LGBMClassifier(), {"num_iterations": 10}) is False
    assert _supports_prefix_selection(LGBMClassifier(), {"max_iter": 10}) is False
    assert _supports_prefix_selection(LGBMClassifier(num_iterations=10), {"learning_rate": 0.1}) is False
    assert _supports_prefix_selection(LGBMClassifier(boosting_type="dart"), {"learning_rate": 0.1}) is False
    assert _supports_prefix_selection(LGBMClassifier(boosting_type="rf"), {"learning_rate": 0.1}) is False
    assert _supports_prefix_selection(LGBMClassifier(boosting="dart"), {"learning_rate": 0.1}) is False
    assert _supports_prefix_selection(LGBMClassifier(), {"boosting_type": "dart"}) is False

    # Explicit n_estimators with confirm_top_k=1 and one confirm seed still runs confirmation at that seed.
    X_train, y_train, X_val, y_val, groups = splits
    model = PairwiseModeler(
        search_space={"n_estimators": hp.choice("n_estimators", [4]), "learning_rate": hp.choice("lr", [0.1])},
        n_iter=1,
        n_jobs=1,
        random_state=42,
        confirm_seeds=(101,),
        confirm_top_k=1,
    )
    model.fit(X_train, y_train, X_val, y_val, validation_groups=groups)
    assert model.confirmation_summary is not None
    assert model.best_params is not None and model.best_params["random_state"] == 101
    assert model.classifier.get_params()["random_state"] == 101


def test_paired_auc_guard_roundoff_and_one_class_pooled_validation() -> None:
    from s2and.model_pairwise import _paired_auc_guard, validation_roc_auc_scores

    # 1.0 - 0.9999 rounds slightly below 1e-4 in float64; inclusive floor still accepts it.
    assert _paired_auc_guard([1.0], [0.9999])["eligible"] is True
    assert _paired_auc_guard([0.9999], [0.9999])["eligible"] is False

    with pytest.raises(ValueError, match="both classes"):
        validation_roc_auc_scores(np.zeros(4, dtype=int), np.linspace(0.1, 0.9, 4), None)
