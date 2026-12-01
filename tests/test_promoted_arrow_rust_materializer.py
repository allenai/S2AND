"""Tests for promoted Arrow/Rust feature materialization."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from s2and.incremental_linking.linker_pairwise import LinkerCandidateBatch
from scripts.linker import train_linker_and_finalize as promoted_train
from scripts.linker.train_linker_and_finalize import (
    _arrow_row_seed_bypass_mask,
    _load_target,
    _resolve_arrow_rust_pair_labels,
)

pytestmark = pytest.mark.tooling


@pytest.fixture
def target_payload() -> dict[str, Any]:
    """Return the smallest valid promoted training target."""
    features = list(promoted_train.promoted_linker_feature_columns())
    return {"feature_count": len(features), "features": features, "params": {"n_estimators": 10}, "metrics": {}}


def test_load_target_accepts_canonical_features(tmp_path: Path, target_payload: dict[str, Any]) -> None:
    target_path = tmp_path / "target.json"
    target_path.write_text(json.dumps(target_payload), encoding="utf-8")
    assert _load_target(target_path)["features"] == target_payload["features"]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        pytest.param(
            {}, r"features must exactly match promoted_linker_feature_columns\(\) in canonical order", id="out-of-order"
        ),
        pytest.param(
            {"params": {"n_estimators": True}},
            r"params\.n_estimators must be a positive integer",
            id="boolean-estimators",
        ),
        pytest.param(
            {"metrics": {"stratified_test_accuracy": 1.0}},
            "metrics must be empty or contain the complete official metric set",
            id="incomplete-metrics",
        ),
    ],
)
def test_load_target_rejects_invalid_payload(
    tmp_path: Path, target_payload: dict[str, Any], overrides: dict[str, Any], message: str
) -> None:
    payload = target_payload | overrides
    if not overrides:
        first, second, *rest = payload["features"]
        payload["features"] = [second, first, *rest]
    path = tmp_path / "target.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="^Promoted target " + message):
        _load_target(path)


def test_arrow_rust_row_seed_bypass_requires_manifest_seed_membership() -> None:
    rows = pd.DataFrame(
        {
            "query_signature_id": ["q", "q", "unseeded"],
            "candidate_component_key": ["match", "other", "other"],
            "split": ["train", "loo", "loo"],
            "query_in_seed_before_holdout": [0, 1, 1],
            "label": [0, 1, 1],
        }
    )
    mask = _arrow_row_seed_bypass_mask(rows, cluster_seeds_require={"q": "seed", "neighbor": "other_seed"})
    np.testing.assert_array_equal(mask, np.asarray([True, True, False]))


def test_arrow_rust_pair_label_resolution_applies_seed_bypass_without_erasing_disallows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[int], list[int], bool]] = []

    def fake_constraints(
        left: np.ndarray,
        right: np.ndarray,
        *,
        dont_merge_cluster_seeds: bool,
        incremental_dont_use_cluster_seeds: bool,
        num_threads: int,
        featurizer: Any,
        suppress_orcid: bool,
    ) -> np.ndarray:
        assert dont_merge_cluster_seeds is True
        assert num_threads == 2
        assert featurizer == "featurizer"
        assert suppress_orcid is True
        calls.append((left.tolist(), right.tolist(), bool(incremental_dont_use_cluster_seeds)))
        if incremental_dont_use_cluster_seeds:
            return np.asarray([-90_000.0, -90_000.0], dtype=np.float64)
        return np.asarray([np.nan, -100_000.0, -90_000.0], dtype=np.float64)

    monkeypatch.setattr(promoted_train, "get_constraint_labels_index_arrays_rust", fake_constraints)
    batch = LinkerCandidateBatch(
        row_count=3,
        left_signature_indices=np.asarray([0, 0, 0], dtype=np.uint32),
        right_signature_indices=np.asarray([1, 2, 3], dtype=np.uint32),
        pair_row_indices=np.asarray([0, 1, 2], dtype=np.uint32),
        row_query_signature_indices=np.asarray([0, 0, 0], dtype=np.uint32),
    )

    labels, summary = _resolve_arrow_rust_pair_labels(
        clusterer=SimpleNamespace(use_default_constraints_as_supervision=True),
        batch=batch,
        featurizer="featurizer",
        n_jobs=2,
        pair_seed_bypass=np.asarray([False, True, True]),
    )

    assert calls == [([0, 0, 0], [1, 2, 3], False), ([0, 0], [2, 3], True)]
    np.testing.assert_allclose(labels, [np.nan, -90_000.0, -90_000.0])
    assert summary["constraint_seed_bypass_pair_count"] == 2
    assert summary["constraint_seed_bypass_batch_calls"] == 1
