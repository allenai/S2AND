from __future__ import annotations

import pytest

import s2and.model as model_module
from s2and import memory_budget
from s2and.data import ANDData
from s2and.featurizer import FeaturizationInfo
from s2and.model import Clusterer
from tests.helpers import build_arrow_training_dataset, build_dummy_dataset
from tests.model_helpers import constant_distance_classifier


def _build_dummy_clusterer_and_dataset(*, name: str = "dummy_predict_memory") -> tuple[Clusterer, ANDData]:
    clusterer = Clusterer(
        FeaturizationInfo(features_to_use=["year_diff", "misc_features"]),
        constant_distance_classifier(features=6),
        n_jobs=1,
        use_default_constraints_as_supervision=False,
    )
    return clusterer, build_dummy_dataset(name, name_counts_index=True)


def _snapshot(*, available_bytes: int, total_ram_bytes: int = 1_000) -> memory_budget.MemorySnapshot:
    return memory_budget.MemorySnapshot(
        total_ram_bytes=total_ram_bytes,
        total_ram_source="test",
        current_rss_bytes=100,
        current_rss_source="rss:test",
        safety_margin_bytes=100,
        available_bytes=available_bytes,
        effective_available_fraction=float(available_bytes) / float(total_ram_bytes),
    )


def test_fastcluster_matrix_budget_uses_float64(monkeypatch, tmp_path):
    """Stored matrices must budget eight bytes for each condensed pair."""
    clusterer, source = _build_dummy_clusterer_and_dataset(name="stored_matrix_precision_budget")
    dataset = build_arrow_training_dataset(source, tmp_path)
    # Without the corrections no block keeps a one-byte copy, so the budget is the matrix alone.
    clusterer.name_conflict_repair_max_distance = None
    clusterer.year_gap_split = False
    clusterer.orcid_join = False
    clusterer.orcid_spelling_split = False
    block = {"a sattar": ["0", "1", "2"]}
    monkeypatch.setattr(
        model_module.memory_budget,
        "memory_snapshot_for_stage",
        lambda **_kwargs: _snapshot(available_bytes=16),
    )

    for predict in (clusterer.make_distance_matrices, clusterer.predict_helper):
        with pytest.raises(MemoryError, match="matrix_bytes=24"):
            predict(block, dataset, total_ram_bytes=1_000)

    baseline, _ = clusterer.predict_helper(block, dataset)
    monkeypatch.setattr(
        model_module.memory_budget,
        "memory_snapshot_for_stage",
        lambda **_kwargs: _snapshot(available_bytes=10_000_000, total_ram_bytes=20_000_000),
    )
    budgeted, distances = clusterer.predict_helper(block, dataset, total_ram_bytes=20_000_000)
    assert distances is None
    assert budgeted == baseline
