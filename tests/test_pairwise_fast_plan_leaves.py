"""Every trained LightGBM model stays inside native fast-plan tree sizes."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pytest
from hyperopt import hp
from hyperopt.pyll import stochastic
from sklearn.base import BaseEstimator

from s2and.consts import MAX_FAST_PLAN_LEAVES, MAX_QUICKSCORER_LEAVES
from s2and.incremental_linking_training.ranker import _build_classic_classifier
from s2and.model import PairwiseModeler
from scripts.pairwise import train_pairwise
from tests.helpers import pairwise_training_args

pytestmark = pytest.mark.tooling

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_leaf_cap_matches_native_lockstep_limit() -> None:
    source = (REPO_ROOT / "s2and_rust/src/lightgbm_booster/fast.rs").read_text(encoding="utf-8")
    match = re.search(r"const MAX_LOCKSTEP_LEAVES: usize = (\d+);", source)
    assert match is not None
    assert int(match.group(1)) == MAX_FAST_PLAN_LEAVES
    space = PairwiseModeler(n_iter=1).search_space
    rng = np.random.default_rng(0)
    samples = [int(stochastic.sample(space["num_leaves"], rng=rng)) for _ in range(128)]
    assert max(samples) <= MAX_FAST_PLAN_LEAVES
    assert min(samples) >= 7
    # The cap is reachable, so the search still covers the full fast range.
    assert max(samples) > MAX_FAST_PLAN_LEAVES // 2


def test_shipped_recipe_is_within_leaf_cap() -> None:
    path = REPO_ROOT / "scripts/pairwise/pairwise_incumbent_v14.json"
    assert set(train_pairwise._load_fixed_parameters(path)) == {"main", "nameless"}


def test_linker_target_params_are_within_leaf_cap() -> None:
    target = json.loads(
        (REPO_ROOT / "tests/fixtures/incremental_linker_training_target.json").read_text(encoding="utf-8")
    )
    classifier = _build_classic_classifier(dict(target["params"]))
    assert classifier.get_params()["num_leaves"] <= MAX_FAST_PLAN_LEAVES


@pytest.mark.parametrize("num_leaves", [MAX_FAST_PLAN_LEAVES + 1, 1, 64.0])
def test_linker_classifier_outside_leaf_cap_is_rejected(num_leaves: object) -> None:
    with pytest.raises(ValueError, match="num_leaves"):
        _build_classic_classifier({"num_leaves": num_leaves})


def test_fixed_parameters_fit_both_heads_without_search(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    arrays: dict[str, Path] = {}
    for role, rows in (("X_train", 200), ("X_val", 80)):
        features = rng.normal(size=(rows, 3))
        arrays[role] = tmp_path / f"{role}.npy"
        np.save(arrays[role], features)
        labels = (features[:, 0] + 0.1 * rng.normal(size=rows) > 0).astype(np.int8)
        arrays["y_" + role.split("_")[1]] = tmp_path / f"y_{role}.npy"
        np.save(arrays["y_" + role.split("_")[1]], labels)
    # The file cannot override the run's thread budget or the featurizer's constraints.
    fixed = {
        "num_leaves": 7,
        "n_estimators": 5,
        "learning_rate": 0.1,
        "min_child_samples": 5,
        "n_jobs": 8,
        "monotone_constraints": "0,0,0",
    }
    args = argparse.Namespace(n_jobs=1)

    # Featurizer info supplies the constraints as a comma-separated string.
    model, auc, selection = train_pairwise._fit_pairwise_model(
        args,
        arrays,
        feature_prefix="",
        monotone_constraints="1,0,0",
        feature_names=["a", "b", "c"],
        validation_groups=np.repeat("toy", 80),
        fixed=fixed,
    )

    assert selection["selected_source"] == "fixed"
    # The summary records the applied values, not the file's overridden ones.
    assert model.best_params == {**fixed, "n_jobs": 1, "monotone_constraints": "1,0,0"}
    assert model.hyperopt_trials_store == {}
    assert model.classifier is not None
    params = model.classifier.get_params()
    assert (params["num_leaves"], params["n_estimators"], params["n_jobs"]) == (7, 5, 1)
    # The search's own estimator defaults stay in force, so a fixed refit repeats the chosen recipe.
    assert (params["tree_learner"], params["monotone_constraints"], params["monotone_constraints_method"]) == (
        "data",
        "1,0,0",
        "advanced",
    )
    # The booster applied the string as three per-feature constraints.
    assert "[monotone_constraints: 1,0,0]" in model.classifier.booster_.model_to_string()
    assert auc > 0.9


@pytest.mark.parametrize(("prefix", "role"), [("", "main"), ("nameless_", "nameless")])
def test_fixed_pairwise_fit_rejects_nonfinite_leaves(tmp_path: Path, prefix: str, role: str) -> None:
    arrays = {
        f"{prefix}X_train": tmp_path / "X_train.npy",
        f"{prefix}X_val": tmp_path / "X_val.npy",
        "y_train": tmp_path / "y_train.npy",
        "y_val": tmp_path / "y_val.npy",
    }
    for key, path in arrays.items():
        values = np.repeat([0, 1], 32)
        np.save(path, values.reshape(-1, 1) if "X_" in key else values)

    with pytest.raises(ValueError, match=rf"{role} pairwise head: tree 0: leaf 0 has non-finite value"):
        train_pairwise._fit_pairwise_model(
            argparse.Namespace(n_jobs=1),
            arrays,
            feature_prefix=prefix,
            monotone_constraints=None,
            feature_names=["score"],
            validation_groups=np.repeat("toy", 64),
            fixed={"learning_rate": 1.75e308, "n_estimators": 2, "num_leaves": 2},
        )


@pytest.mark.parametrize(
    "payload", [{"main": {"num_leaves": 7}}, {"main": {"num_leaves": 7}, "nameless": {"num_leaves": 300}}]
)
def test_fixed_parameters_need_both_heads_within_leaf_cap(tmp_path: Path, payload: dict[str, object]) -> None:
    path = tmp_path / "fixed.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SystemExit, match="--fixed-parameters"):
        train_pairwise._load_fixed_parameters(path)


def test_quickscorer_leaf_cap_matches_native_limit() -> None:
    source = (REPO_ROOT / "s2and_rust/src/lightgbm_booster/fast.rs").read_text(encoding="utf-8")
    match = re.search(r"const MAX_QUICKSCORER_LEAVES: usize = (\d+);", source)
    assert match is not None
    assert int(match.group(1)) == MAX_QUICKSCORER_LEAVES
    space = PairwiseModeler(n_iter=1, max_leaves=MAX_QUICKSCORER_LEAVES).search_space
    rng = np.random.default_rng(0)
    samples = [int(stochastic.sample(space["num_leaves"], rng=rng)) for _ in range(128)]
    assert max(samples) <= MAX_QUICKSCORER_LEAVES
    assert min(samples) >= 7
    assert max(samples) > MAX_QUICKSCORER_LEAVES // 2


@pytest.mark.parametrize("max_leaves", [0, True, MAX_FAST_PLAN_LEAVES + 1])
def test_pairwise_modeler_rejects_invalid_max_leaves(max_leaves: object) -> None:
    with pytest.raises(ValueError, match="max_leaves"):
        PairwiseModeler(n_iter=1, max_leaves=max_leaves)  # type: ignore[arg-type]


class _PrecomputedScores(BaseEstimator):
    def __init__(self, candidate: int = 0):
        self.candidate = candidate

    def fit(self, _features: np.ndarray, _labels: np.ndarray) -> _PrecomputedScores:
        return self

    def predict_proba(self, candidates: np.ndarray) -> np.ndarray:
        scores = candidates[:, self.candidate]
        return np.column_stack((1 - scores, scores))


@pytest.mark.parametrize(
    ("groups", "winner", "losses"),
    [
        (None, 0, {0: -15 / 16, 1: -13 / 16}),
        (np.repeat(["large", "small"], [6, 2]), 1, {0: -0.5, 1: -(8 / 9 + 1) / 2}),
    ],
    ids=["pooled", "dataset-mean"],
)
def test_pairwise_search_uses_the_best_validation_score(
    groups: np.ndarray | None, winner: int, losses: dict[int, float]
) -> None:
    scores = np.array(
        [[0.1, 0.1], [0.9, 0.9], [0.2, 0.2], [0.8, 0.8], [0.3, 0.65], [0.7, 0.4], [0.6, 0.05], [0.4, 0.15]]
    )
    labels = np.tile([0, 1], 4)
    model = PairwiseModeler(
        estimator=_PrecomputedScores(), search_space={"candidate": hp.choice("candidate", [0, 1])}, n_iter=6
    )
    trials = model.fit(scores, labels, scores, labels, validation_groups=groups)

    assert model.best_params == {"candidate": winner}
    assert {trial["misc"]["vals"]["candidate"][0]: trial["result"]["loss"] for trial in trials.trials} == losses


def test_pairwise_search_rejects_one_class_validation_group() -> None:
    scores = np.array([[0.1], [0.9], [0.5]])
    labels = np.array([0, 1, 1])
    model = PairwiseModeler(estimator=_PrecomputedScores(), search_space={"candidate": 0}, n_iter=1)

    with pytest.raises(ValueError, match="Validation group 'small' must contain both classes"):
        model.fit(scores, labels, scores, labels, validation_groups=np.array(["large", "large", "small"]))


def _toy_arrays(tmp_path: Path) -> dict[str, Path]:
    rng = np.random.default_rng(0)
    arrays: dict[str, Path] = {}
    for split, rows in (("train", 200), ("val", 80)):
        features = rng.normal(size=(rows, 3))
        arrays[f"X_{split}"] = tmp_path / f"X_{split}.npy"
        arrays[f"y_{split}"] = tmp_path / f"y_{split}.npy"
        np.save(arrays[f"X_{split}"], features)
        np.save(arrays[f"y_{split}"], (features[:, 0] + 0.5 * rng.normal(size=rows) > 0).astype(np.int8))
    return arrays


def test_model_seed_replaces_pinned_seeds_on_both_heads(tmp_path: Path) -> None:
    # Bagging and column sampling make the fit depend on the seed.
    recipe = {
        "num_leaves": 7,
        "n_estimators": 20,
        "min_child_samples": 5,
        "subsample": 0.5,
        "subsample_freq": 1,
        "colsample_bytree": 0.67,
    }
    pinned = {"random_state": 42, "bagging_seed": 400, "feature_fraction_seed": 30056, "data_random_seed": 175}
    fixed_path = tmp_path / "fixed.json"
    fixed_path.write_text(json.dumps({"main": recipe, "nameless": {**recipe, **pinned}}), encoding="utf-8")
    other_pins_path = tmp_path / "other_pins.json"
    other_pins = {"random_state": 7, "bagging_seed": 1, "feature_fraction_seed": 2, "seed": 3}
    other_pins_path.write_text(
        json.dumps({head: {**recipe, **other_pins} for head in ("main", "nameless")}), encoding="utf-8"
    )

    # Without a model seed the file is used verbatim, so a historical recipe replays bit for bit.
    assert train_pairwise._load_fixed_parameters(fixed_path)["nameless"] == {**recipe, **pinned}
    seeded = train_pairwise._load_fixed_parameters(fixed_path, model_seed=5)
    assert seeded == {"main": {**recipe, "random_state": 5}, "nameless": {**recipe, "random_state": 5}}
    assert train_pairwise._load_fixed_parameters(other_pins_path, model_seed=5) == seeded

    arrays = _toy_arrays(tmp_path)
    X_val = np.load(arrays["X_val"])

    def predictions(path: Path, seed: int) -> np.ndarray:
        model, _, _ = train_pairwise._fit_pairwise_model(
            argparse.Namespace(n_jobs=1),
            arrays,
            feature_prefix="",
            monotone_constraints=None,
            feature_names=["a", "b", "c"],
            validation_groups=np.repeat("toy", 80),
            fixed=train_pairwise._load_fixed_parameters(path, model_seed=seed)["nameless"],
        )
        return model.predict_proba(X_val)[:, 1]

    first = predictions(fixed_path, 5)
    np.testing.assert_array_equal(first, predictions(other_pins_path, 5))
    assert not np.array_equal(first, predictions(fixed_path, 6))


def test_model_seed_must_be_non_negative(tmp_path: Path) -> None:
    args = pairwise_training_args(tmp_path, model_seed=-1)
    with pytest.raises(SystemExit, match="--model-seed"):
        train_pairwise._preflight_pairwise(args)
