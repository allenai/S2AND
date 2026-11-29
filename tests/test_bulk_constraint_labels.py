"""Check exact bulk label bits across native constraints and supervision."""

from itertools import combinations
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from s2and.consts import LARGE_INTEGER
from s2and.feature_port import _get_rust_featurizer
from s2and.featurizer import FeaturizationInfo
from s2and.model import Clusterer, FastCluster, distances
from s2and.rust_calls import _get_constraint_labels_block_upper_triangle_indexed_rust
from tests.helpers import build_arrow_training_dataset, build_dummy_dataset
from tests.model_helpers import constant_distance_classifier


@pytest.fixture(scope="module")
def native(tmp_path_factory: pytest.TempPathFactory) -> Any:
    dataset = build_arrow_training_dataset(
        build_dummy_dataset("bulk-labels", name_counts_index=True), tmp_path_factory.mktemp("bulk-labels")
    )
    return _get_rust_featurizer(dataset)


@pytest.mark.parametrize(
    ("tile", "constraints_enabled", "overrides_enabled"),
    [
        ((2, 3), False, False),
        ((2, 3), False, True),
        ((2, 3), True, False),
        ((2, 3), True, True),
        ((32, 64), True, True),
    ],
)
def test_bulk_labels_preserve_scalar_bits(
    native: Any,
    monkeypatch: pytest.MonkeyPatch,
    tile: tuple[int, int],
    constraints_enabled: bool,
    overrides_enabled: bool,
) -> None:
    """Fail if a native constraint or either supervision orientation changes output bits."""
    signatures = list(native.signature_ids())
    indices = list(range(len(signatures)))
    pairs = list(combinations(signatures, 2))
    rng = np.random.default_rng(917)
    values = rng.integers(0, 2**64, size=len(pairs), dtype=np.uint64).view(np.float64).tolist()
    values[:11] = [0.25, -0.0, np.nan, np.inf, -np.inf, 0.0, float(LARGE_INTEGER), 1e-300, 1e300, 0.5, 0.75]
    values[11:15] = (
        np.asarray(
            [0x7FF0000000000001, 0x7FF8000000000042, 0xFFF0000000000001, 0xFFF8000000000042],
            dtype=np.uint64,
        )
        .view(np.float64)
        .tolist()
    )
    supervision: dict[tuple[str, str], float] = {}
    if overrides_enabled:
        supervision = {
            pair[::-1] if index % 2 else pair: values[index]
            for index, pair in enumerate(pairs)
            if index < 15 or index % 5 != 4
        }
        supervision[pairs[0][::-1]] = 0.75

    labels = np.full(len(pairs), np.nan, dtype=np.float64)
    if constraints_enabled:
        labels = _get_constraint_labels_block_upper_triangle_indexed_rust(
            indices, featurizer=native, large_integer=LARGE_INTEGER, num_threads=1
        )
    expected_overrides: dict[int, float] = {}
    for offset, pair in enumerate(pairs):
        if pair in supervision or pair[::-1] in supervision:
            value = supervision[pair] if pair in supervision else supervision[pair[::-1]]
            expected_overrides[offset] = float(value - LARGE_INTEGER)
            labels[offset] = expected_overrides[offset]
    scored = np.isnan(labels)
    expected = np.full(len(pairs), 0.25, dtype=np.float64)
    expected[~scored] = labels[~scored] + LARGE_INTEGER

    def fill(block_indices, output, large_integer, offsets, overrides, *args, **kwargs):
        np.testing.assert_array_equal(offsets, list(expected_overrides))
        expected_bits = np.asarray(list(expected_overrides.values()), dtype=np.float64).view(np.uint64)
        np.testing.assert_array_equal(overrides.view(np.uint64), expected_bits)
        return native.fill_block_distances_indexed(
            block_indices, output, large_integer, offsets, overrides, *args, **kwargs
        )

    row_band, column_block = tile
    monkeypatch.setattr(distances, "_one_pass_tile_overrides", {"row_band": row_band, "column_block": column_block})
    info = FeaturizationInfo(["year_diff"])
    clusterer = Clusterer(
        featurizer_info=info,
        classifier=constant_distance_classifier(0.25, features=info),
        cluster_model=FastCluster(linkage="average"),
        n_jobs=1,
        use_default_constraints_as_supervision=constraints_enabled,
    )
    with np.errstate(over="ignore"):
        observed = clusterer._make_distance_matrices_from_verified_rust_featurizer(
            {"block": signatures},
            SimpleNamespace(fill_block_distances_indexed=fill),
            signature_index_by_id=dict(zip(signatures, indices, strict=True)),
            partial_supervision=supervision,
        )["block"]
    np.testing.assert_array_equal(observed.view(np.uint64), expected.view(np.uint64))
