"""Tests for linker classifier seeding, FastPlan budgets, and reviewed-cutoff reuse."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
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


def test_out_of_fold_summary_links_each_query_top_candidate_above_its_view_cutoff() -> None:
    scored = pd.DataFrame(
        {
            "fold": [0, 0, 0, 0, 1, 1],
            "query_group_id": ["q1", "q1", "q2", "q2", "q3", "q4"],
            "initial_only": [False, False, False, False, True, True],
            "label": [1, 0, 0, 1, 1, 0],
            # q3 ties its cutoff and abstains, as the packaged gate does.
            "probability": [0.9, 0.5, 0.7, 0.4, 0.8, 0.95],
        }
    )
    summary = train_linker_and_finalize._out_of_fold_summary(scored, t_full=0.6, t_init=0.8)
    assert summary["row_auc"] == pytest.approx(4 / 9)
    assert summary["per_fold_row_auc"] == [pytest.approx(0.5), pytest.approx(0.0)]
    assert summary["pooled"] == {
        "queries": 4,
        "queries_with_positive": 3,
        "top1_accuracy_given_positive": pytest.approx(2 / 3),
        "link_rate": pytest.approx(3 / 4),
        "link_precision": pytest.approx(1 / 3),
        "recall_of_linkable": pytest.approx(1 / 3),
    }
    assert summary["full"]["link_precision"] == pytest.approx(1 / 2)
    assert summary["initial_only"] == {
        "queries": 2,
        "queries_with_positive": 1,
        "top1_accuracy_given_positive": pytest.approx(1.0),
        "link_rate": pytest.approx(1 / 2),
        "link_precision": pytest.approx(0.0),
        "recall_of_linkable": pytest.approx(0.0),
    }


def test_out_of_fold_report_holds_out_whole_blocks_and_scores_only_gold_labeled_candidates() -> None:
    from s2and.incremental_linking.features import promoted_linker_feature_columns

    rng = np.random.default_rng(0)
    features = promoted_linker_feature_columns()
    rows = []
    for block in range(4):
        for query in range(10):
            for rank, label in enumerate((1, 0, 0, None)):
                signal = {features[0]: rng.normal() + 3.0 * (label == 1)}
                rows.append(
                    {
                        **{feature: rng.normal() for feature in features},
                        **signal,
                        "retrieval_rank": rank + 1,
                        "dataset": f"block {block}",
                        "query_group_id": f"{block}-{query}",
                        "query_view": "initial_only" if query % 2 else "full",
                        "query_author": "A Smith",
                        "candidate_gold_scored": label is not None,
                        "label": label,
                    }
                )
    frame = pd.DataFrame(rows)
    spec = {
        "feature_columns": list(features),
        "best_params": {"n_estimators": 5, "min_child_samples": 2},
        "random_state": 13,
    }
    report = train_linker_and_finalize._out_of_fold_report(frame, spec, cutoff_gate_config(0.6, 0.8), folds=2, n_jobs=1)
    assert (report["folds"], report["blocks"], report["rows"], report["positive_rows"]) == (2, 4, 120, 40)
    assert report["row_auc"] > 0.9 and len(report["per_fold_row_auc"]) == 2
    assert report["pooled"]["queries"] == 40
    with pytest.raises(ValueError, match="at least 5 blocks"):
        train_linker_and_finalize._out_of_fold_report(frame, spec, cutoff_gate_config(0.6, 0.8), folds=5, n_jobs=1)
