"""Exercise the public pairwise search and its fixed-parameter replay on small fits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pytest
from hyperopt import hp
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression

from s2and.model_pairwise import PairwiseModeler, _fitted_forest_stats, validation_roc_auc_scores
from scripts.pairwise import train_pairwise


@pytest.fixture
def splits() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(9)
    X = rng.normal(size=(750, 6))
    y = (X[:, 0] - 0.6 * X[:, 1] + X[:, 2] * X[:, 3] + 0.55 * rng.normal(size=len(X)) > 0).astype(int)
    return X[:500], y[:500], X[500:], y[500:], np.repeat(["large", "small"], [150, 100])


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


def test_searched_recipe_replays_exactly_as_fixed_parameters(splits: tuple[np.ndarray, ...], tmp_path: Path) -> None:
    X_train, y_train, X_val, y_val, groups = splits
    arrays: dict[str, Path] = {}
    for key, values in (("X_train", X_train), ("y_train", y_train), ("X_val", X_val), ("y_val", y_val)):
        arrays[key] = tmp_path / f"{key}.npy"
        np.save(arrays[key], values)
    constraints = "1,0,0,0,0,0"
    searched = PairwiseModeler(
        search_space={"num_leaves": hp.choice("num_leaves", [4, 8]), "n_estimators": hp.choice("n_estimators", [6])},
        monotone_constraints=constraints,
        n_iter=2,
        n_jobs=1,
    )
    searched.fit(X_train, y_train, X_val, y_val, validation_groups=groups)
    assert searched.best_params is not None

    fixed, _, _ = train_pairwise._fit_pairwise_model(
        argparse.Namespace(n_jobs=1),
        arrays,
        feature_prefix="",
        monotone_constraints=constraints,
        feature_names=[f"f{i}" for i in range(X_train.shape[1])],
        validation_groups=groups,
        fixed=searched.best_params,
    )
    assert fixed.classifier.get_params()["random_state"] == train_pairwise.DEFAULT_SEARCH_FIT_SEED
    np.testing.assert_allclose(fixed.predict_proba(X_val)[:, 1], searched.predict_proba(X_val)[:, 1], rtol=1e-13)


def test_search_keeps_its_trials_when_the_refit_check_fails(
    splits: tuple[np.ndarray, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    X_train, y_train, X_val, y_val, groups = splits
    arrays: dict[str, Path] = {}
    for key, values in (("X_train", X_train), ("y_train", y_train), ("X_val", X_val), ("y_val", y_val)):
        arrays[key] = tmp_path / f"{key}.npy"
        np.save(arrays[key], values)
    # Reverse the retained model's scores so its validation AUC cannot match the winning trial.
    original = PairwiseModeler.predict_proba
    monkeypatch.setattr(PairwiseModeler, "predict_proba", lambda self, X: original(self, X)[:, ::-1])
    args = argparse.Namespace(n_jobs=1, trials_per_head=2, max_leaves=8, model_seed=3, trees=5, search_dir=tmp_path)
    with pytest.raises(ValueError):
        train_pairwise._fit_pairwise_model(
            args,
            arrays,
            feature_prefix="",
            monotone_constraints=None,
            feature_names=[f"f{i}" for i in range(X_train.shape[1])],
            validation_groups=groups,
            fixed=None,
        )
    assert len(json.loads((tmp_path / "main_trials.json").read_bytes())) == 2


def test_shortlist_skips_near_duplicate_recipes() -> None:
    ranked = [
        {"parameters": {"learning_rate": 0.100, "num_leaves": 31, "random_state": 1}},
        {"parameters": {"learning_rate": 0.105, "num_leaves": 31, "random_state": 2}},
        {"parameters": {"learning_rate": 0.100, "num_leaves": 63, "random_state": 1}},
        {"parameters": {"learning_rate": 0.010, "num_leaves": 31, "random_state": 1}},
    ]
    assert train_pairwise.diverse_shortlist(ranked, 2) == [ranked[0]["parameters"], ranked[2]["parameters"]]
    assert len(train_pairwise.diverse_shortlist(ranked, 5)) == 3


def test_generic_sklearn_estimator_stays_compatible(splits: tuple[np.ndarray, ...]) -> None:
    X_train, y_train, X_val, y_val, groups = splits
    model = PairwiseModeler(
        estimator=LogisticRegression(max_iter=200),
        search_space={"C": hp.choice("C", [0.1, 1.0])},
        n_iter=2,
        n_jobs=1,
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
    assert model.fitted_num_trees is None
    probs = model.predict_proba(X_val)[:, 1]
    assert probs.shape == y_val.shape and np.isfinite(probs).all()


def test_pooled_validation_requires_both_classes() -> None:
    with pytest.raises(ValueError, match="both classes"):
        validation_roc_auc_scores(np.zeros(4, dtype=int), np.linspace(0.1, 0.9, 4), None)
