from __future__ import annotations

from types import SimpleNamespace

import numpy as np

import s2and.featurizer as featurizer_mod
from s2and import feature_port, memory_budget
from s2and.featurizer import FeaturizationInfo, many_pairs_featurize
from tests.helpers import build_dummy_dataset


def _pin_stable_rss(monkeypatch, rss_bytes: int = 256 * 1024 * 1024) -> None:
    """Keep chunk-size contract tests independent from live process RSS movement."""

    monkeypatch.setattr(
        memory_budget,
        "current_rss_bytes_best_effort",
        lambda _total_ram_bytes: (int(rss_bytes), "test"),
    )


def _build_pairs(count: int) -> list[tuple[str, str, float]]:
    signature_ids = [str(i) for i in range(9)]
    pairs: list[tuple[str, str, float]] = []
    for idx in range(count):
        left = signature_ids[idx % len(signature_ids)]
        right = signature_ids[(idx + 1) % len(signature_ids)]
        if left == right:
            right = signature_ids[(idx + 2) % len(signature_ids)]
        pairs.append((left, right, 0.0))
    return pairs


class FakeIndexedRustFeaturizer:
    def __init__(
        self,
        signature_ids: list[str],
        *,
        call_sizes: list[int] | None = None,
        selected_indices_seen: list[list[int] | None] | None = None,
        indexed_pairs_seen: list[tuple[int, int]] | None = None,
    ) -> None:
        self._signature_ids = list(signature_ids)
        self.call_sizes = call_sizes
        self.selected_indices_seen = selected_indices_seen
        self.indexed_pairs_seen = indexed_pairs_seen

    def signature_ids(self) -> list[str]:
        return list(self._signature_ids)

    def featurize_pairs_matrix_indexed(self, pairs, selected_indices, num_threads, nan_value):
        del num_threads, nan_value
        if self.indexed_pairs_seen is not None:
            self.indexed_pairs_seen.extend((int(left), int(right)) for left, right in pairs)
        if self.call_sizes is not None:
            self.call_sizes.append(len(pairs))
        if self.selected_indices_seen is not None:
            self.selected_indices_seen.append(None if selected_indices is None else list(selected_indices))
        if selected_indices is None:
            return np.zeros((len(pairs), featurizer_mod.NUM_FEATURES), dtype=np.float64)
        return np.zeros((len(pairs), len(selected_indices)), dtype=np.float64)


def test_rust_batch_uses_configured_plan_and_normalizes_integer_ids(monkeypatch):
    dataset = build_dummy_dataset("dummy_rust_chunking", name_counts_index=True)
    featurizer_info = FeaturizationInfo(features_to_use=["year_diff", "misc_features"])
    _pin_stable_rss(monkeypatch)

    call_sizes = []
    selected_indices_seen: list[list[int] | None] = []
    indexed_pairs_seen: list[tuple[int, int]] = []
    fake_rust_featurizer = FakeIndexedRustFeaturizer(
        sorted(dataset.signatures.keys()),
        call_sizes=call_sizes,
        selected_indices_seen=selected_indices_seen,
        indexed_pairs_seen=indexed_pairs_seen,
    )
    pairs = [(int(left), int(right), label) for left, right, label in _build_pairs(5)]
    plan_kwargs = {}
    compute_plan = memory_budget.compute_rust_batch_chunk_plan

    def _plan(**kwargs):
        plan_kwargs.update(kwargs)
        return compute_plan(**{**kwargs, "base_chunk_pairs": 2, "max_chunk_pairs": 2})

    monkeypatch.setattr(memory_budget, "compute_rust_batch_chunk_plan", _plan)
    monkeypatch.setattr(
        feature_port,
        "_get_rust_feature_data",
        lambda _dataset, **_kw: fake_rust_featurizer,
    )

    # The fake featurizer stands in for the dataset's Arrow-built one.
    arrow_backed = SimpleNamespace(name=dataset.name, arrow_dataset=object())
    features, labels, _ = many_pairs_featurize(
        pairs,  # type: ignore[arg-type]
        arrow_backed,  # type: ignore[arg-type]
        featurizer_info,
        n_jobs=2,
        nan_value=np.nan,
        total_ram_bytes=2 * 1024 * 1024 * 1024,
    )

    assert call_sizes == [2, 2, 1]
    assert plan_kwargs["total_ram_bytes"] == 2 * 1024 * 1024 * 1024
    expected_indices = sorted(
        {
            idx
            for feature_group in featurizer_info.features_to_use
            for idx in featurizer_info.feature_group_to_index[feature_group]
        }
    )
    assert selected_indices_seen == [expected_indices, expected_indices, expected_indices]
    signature_index = {sig_id: idx for idx, sig_id in enumerate(sorted(dataset.signatures.keys()))}
    expected_indexed_pairs = [
        (signature_index[str(left)], signature_index[str(right)]) for left, right, _label in pairs
    ]

    assert indexed_pairs_seen == expected_indexed_pairs
    assert features.shape[0] == len(pairs)
    assert labels.shape[0] == len(pairs)
