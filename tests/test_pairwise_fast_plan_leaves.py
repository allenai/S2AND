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
from s2and.model_pairwise import DEFAULT_PAIRWISE_SEARCH_MAX_LEAVES
from scripts.pairwise import train_pairwise
from tests.helpers import pairwise_training_args

pytestmark = pytest.mark.tooling

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_leaf_cap_matches_native_lockstep_limit() -> None:
    source = (REPO_ROOT / "s2and_rust/src/lightgbm_booster/fast.rs").read_text(encoding="utf-8")
    match = re.search(r"const MAX_LOCKSTEP_LEAVES: usize = (\d+);", source)
    assert match is not None
    assert int(match.group(1)) == MAX_FAST_PLAN_LEAVES
    default_space = PairwiseModeler(n_iter=1).search_space
    rng = np.random.default_rng(0)
    default_samples = [int(stochastic.sample(default_space["num_leaves"], rng=rng)) for _ in range(128)]
    assert max(default_samples) <= DEFAULT_PAIRWISE_SEARCH_MAX_LEAVES
    assert min(default_samples) >= 8
    assert max(default_samples) > DEFAULT_PAIRWISE_SEARCH_MAX_LEAVES // 2
    full_space = PairwiseModeler(n_iter=1, max_leaves=MAX_FAST_PLAN_LEAVES).search_space
    samples = [int(stochastic.sample(full_space["num_leaves"], rng=rng)) for _ in range(128)]
    assert max(samples) <= MAX_FAST_PLAN_LEAVES
    assert min(samples) >= 8
    # The cap is reachable when explicitly requested, so the search can still cover the full fast range.
    assert max(samples) > MAX_FAST_PLAN_LEAVES // 2


@pytest.mark.parametrize("name", ["pairwise_incumbent_h13.json", "pairwise_incumbent_v14.json"])
def test_shipped_incumbent_is_within_leaf_cap(name: str) -> None:
    path = REPO_ROOT / "scripts/pairwise" / name
    assert set(train_pairwise._load_incumbent_parameters(path)) == {"main", "nameless"}


@pytest.mark.parametrize("num_leaves", [MAX_FAST_PLAN_LEAVES + 1, 1, "99", None])
def test_incumbent_outside_leaf_cap_is_rejected(tmp_path: Path, num_leaves: object) -> None:
    parameters = {"learning_rate": 0.05}
    if num_leaves is not None:
        parameters["num_leaves"] = num_leaves
    path = tmp_path / "incumbent.json"
    path.write_text(json.dumps({"nameless": parameters}), encoding="utf-8")
    with pytest.raises(SystemExit, match="num_leaves"):
        train_pairwise._load_incumbent_parameters(path)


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
    args = argparse.Namespace(n_iter=50, n_jobs=1)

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

    assert selection == {
        "selected_source": "fixed",
        "fixed_validation_dataset_mean_roc_auc": auc,
        "validation_dataset_mean_roc_auc": auc,
        "validation_roc_auc_by_dataset": {"toy": auc},
    }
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
            argparse.Namespace(n_iter=1, n_jobs=1),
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


def test_fixed_parameters_exclude_incumbents_before_data_loads(tmp_path: Path) -> None:
    fixed = tmp_path / "fixed.json"
    fixed.write_text(json.dumps({"main": {"num_leaves": 7}, "nameless": {"num_leaves": 7}}), encoding="utf-8")
    args = pairwise_training_args(tmp_path, fixed_parameters=fixed, incumbent_parameters=fixed)
    with pytest.raises(SystemExit, match="do not combine"):
        train_pairwise._preflight_pairwise(args)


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


@pytest.mark.parametrize("max_leaves", [1, 0, -4, True, MAX_FAST_PLAN_LEAVES + 1])
def test_pairwise_modeler_rejects_invalid_max_leaves(max_leaves: object) -> None:
    with pytest.raises(ValueError, match="max_leaves"):
        PairwiseModeler(n_iter=1, max_leaves=max_leaves)  # type: ignore[arg-type]


def test_train_pairwise_search_uses_default_leaf_cap_and_records_forest_size(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    arrays: dict[str, Path] = {}
    for role, rows in (("X_train", 200), ("X_val", 80)):
        features = rng.normal(size=(rows, 3))
        arrays[role] = tmp_path / f"{role}.npy"
        np.save(arrays[role], features)
        labels = (features[:, 0] + 0.2 * rng.normal(size=rows) > 0).astype(np.int8)
        arrays["y_" + role.split("_")[1]] = tmp_path / f"y_{role}.npy"
        np.save(arrays["y_" + role.split("_")[1]], labels)

    args = argparse.Namespace(n_iter=2, n_jobs=1)
    model, auc, selection = train_pairwise._fit_pairwise_model(
        args,
        arrays,
        feature_prefix="",
        monotone_constraints="1,0,0",
        feature_names=["a", "b", "c"],
        validation_groups=np.repeat("toy", 80),
    )

    assert model.max_leaves == DEFAULT_PAIRWISE_SEARCH_MAX_LEAVES
    assert model.best_params["num_leaves"] <= DEFAULT_PAIRWISE_SEARCH_MAX_LEAVES
    assert selection["selected_source"] == "search"
    assert selection["search_validation_dataset_mean_roc_auc"] == auc
    assert isinstance(selection["search_num_trees"], int)
    assert selection["search_num_trees"] > 0
    assert isinstance(selection["search_total_leaves"], int)
    assert selection["search_total_leaves"] >= selection["search_num_trees"]

    qs_args = argparse.Namespace(n_iter=2, n_jobs=1, max_leaves=MAX_QUICKSCORER_LEAVES)
    qs_model, _, _ = train_pairwise._fit_pairwise_model(
        qs_args,
        arrays,
        feature_prefix="",
        monotone_constraints="1,0,0",
        feature_names=["a", "b", "c"],
        validation_groups=np.repeat("toy", 80),
    )
    assert qs_model.max_leaves == MAX_QUICKSCORER_LEAVES
    assert qs_model.best_params["num_leaves"] <= MAX_QUICKSCORER_LEAVES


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

    with pytest.raises(ValueError, match="Validation group 'mined' must contain both classes"):
        model.fit(scores, labels, scores, labels, validation_groups=np.array(["benchmark", "benchmark", "mined"]))
