"""Tests for linker classifier seeding, FastPlan budgets, and reviewed-cutoff reuse."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from s2and.incremental_linking_training.gate import cutoff_gate_config
from s2and.incremental_linking_training.ranker import (
    _build_classic_classifier,
    validate_linker_fast_plan_budgets,
)
from scripts.linker import train_linker_and_finalize

pytestmark = pytest.mark.tooling


def test_bagging_seed_pinned() -> None:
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


def test_only_a_reviewed_published_bundle_reuses_cutoffs(tmp_path: Path) -> None:
    from s2and.incremental_linking.contracts import canonical_json_digest

    target = {"feature_count": 2, "features": ["f0", "f1"], "metrics": {}, "params": {"n_estimators": 80}}
    gate = cutoff_gate_config(0.868, 0.792)
    bundle = tmp_path / "published"
    (bundle / "incremental_linker").mkdir(parents=True)
    metadata_path = bundle / "incremental_linker/metadata.json"
    metadata = {
        "target_spec_digest": canonical_json_digest(target),
        "gate_config": gate,
        "fit_pool_task_content_sha256": "1" * 64,
    }
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    manifest_path = bundle / "manifest.json"
    manifest_path.write_text(json.dumps({"sha256": {"incremental_linker/metadata.json": "0" * 64}}), encoding="utf-8")

    def matches(
        gate_config: dict[str, Any] = gate, candidate: dict[str, Any] = target, fit_digest: str = "1" * 64
    ) -> bool:
        return train_linker_and_finalize._matches_published_bundle(
            bundle, target=candidate, gate_config=gate_config, fit_pool_digest=fit_digest
        )

    assert matches()
    assert not matches(fit_digest="2" * 64)
    assert not matches(cutoff_gate_config(0.90, 0.792))
    assert not matches(candidate=target | {"params": {"n_estimators": 81}})
    # Matching cutoff values with other weights is not the reviewed gate.
    spoofed = cutoff_gate_config(0.10, 0.10)
    spoofed["training_summary"] = {"t_full": 0.868, "t_init": 0.792}
    metadata_path.write_text(json.dumps(metadata | {"gate_config": spoofed}), encoding="utf-8")
    assert not matches()
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    for marker in (train_linker_and_finalize.PROVISIONAL_CUTOFFS_MARKER, "SMOKE_MODE_DO_NOT_SHIP.json"):
        (bundle / marker).write_text("{}", encoding="utf-8")
        assert not matches()
        (bundle / marker).unlink()


def test_classic_classifier_strips_all_thread_aliases() -> None:
    aliased = {
        "n_estimators": 10,
        "num_leaves": 8,
        "num_threads": 16,
        "num_thread": 16,
        "nthread": 16,
        "nthreads": 16,
        "verbose": 2,
    }
    clf = _build_classic_classifier(aliased, n_jobs=2, random_state=13)
    params = clf.get_params()
    assert params["n_jobs"] == 2
    for alias in ("num_threads", "num_thread", "nthread", "nthreads", "verbose"):
        assert alias not in params
