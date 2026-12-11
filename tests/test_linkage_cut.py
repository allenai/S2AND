"""Check the native linkage cut and observation distances against values frozen from SciPy.

The fixture holds SciPy 1.17.1 ``fcluster(criterion="distance")`` labels, its ``is_valid_linkage``
rejections, and ``pdist`` Euclidean distances. Cluster numbers become cluster ids, so they must not change.
"""

from __future__ import annotations

import json
from pathlib import Path

import fastcluster
import numpy as np
import pytest

from s2and.model_pairwise import _FASTCLUSTER_METHOD_INDEX, FastCluster, cut_linkage, euclidean_condensed

REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures" / "linkage_cut_scipy_reference.json").read_text(encoding="utf-8")
)


CUTS = {case["case"]: case for case in REFERENCE["cuts"]}


@pytest.mark.parametrize(
    "case_name",
    [
        "uniform-single-2",  # Cut immediately before and exactly at the only merge.
        "uniform-average-3",  # Visit an internal child before the root's singleton.
        "ties-complete-5",  # Visit both subtrees and admit tied merges together.
        "ties-single-3",  # A zero-height merge crosses the cut at zero.
        "hard-average-5",  # The cut preserves the large finite hard-negative height.
        "inversion",
        "nan-height",
        "inf-height",
        "one-merge",  # SciPy skips the negative-height check for a single merge.
    ],
)
def test_cut_numbers_clusters_as_scipy(case_name: str) -> None:
    case = CUTS[case_name]
    tree = np.asarray(case["tree"], dtype=np.float64)
    for cutoff, expected in zip(case["cutoffs"], case["labels"], strict=True):
        labels = cut_linkage(tree, cutoff)
        assert labels.dtype == np.int32
        assert labels.tolist() == expected, cutoff


@pytest.mark.parametrize("case", REFERENCE["rejected"], ids=lambda case: case["case"])
def test_cut_rejects_trees_scipy_rejects(case: dict) -> None:
    with pytest.raises(ValueError):
        cut_linkage(np.asarray(case["tree"], dtype=np.float64), 0.3)


def test_negative_distances_still_raise() -> None:
    with pytest.raises(ValueError, match="negative distances"):
        FastCluster(eps=0.5).fit(np.array([-0.1, 0.2, 0.3]))


@pytest.mark.parametrize(
    "case",
    [case for case in REFERENCE["distances"] if len(case["observations"]) in {1, 6}],
    ids=lambda case: f"{len(case['observations'])}-rows",
)
def test_observation_distances_equal_scipy_bits(case: dict) -> None:
    observations = np.array([[float.fromhex(value) for value in row] for row in case["observations"]])
    expected = [float.fromhex(value) for value in case["distances"]]
    assert euclidean_condensed(observations).tolist() == expected
    # Strided input reads the same values.
    assert euclidean_condensed(np.asfortranarray(observations)).tolist() == expected


def test_observation_distances_reject_non_real_values() -> None:
    with pytest.raises(ValueError):
        euclidean_condensed(np.array([[0j], [2j]]))


def test_method_indices_match_fastcluster() -> None:
    assert _FASTCLUSTER_METHOD_INDEX == fastcluster.mthidx


def _python_reference_lmc_piece(tree: np.ndarray, eps: float, low_eps: float, min_size: int) -> np.ndarray:
    """Reference Python implementation of LMC_piece for Python-to-Rust parity."""
    hi = cut_linkage(tree, eps).astype(np.int64)
    if low_eps >= eps:
        return hi.astype(np.int32)
    lo = cut_linkage(tree, low_eps).astype(np.int64)
    _, lo_inv = np.unique(lo, return_inverse=True)
    stride = int(lo_inv.max()) + 1
    piece = hi * stride + lo_inv
    ids, inv, sizes = np.unique(piece, return_inverse=True, return_counts=True)
    parent = ids // stride
    order = np.argsort(parent, kind="stable")
    bounds = np.flatnonzero(np.diff(parent[order])) + 1
    target = np.empty(len(ids), dtype=np.int64)
    for grp in np.split(order, bounds):
        big = grp[sizes[grp] >= min_size]
        if len(big) <= 1:
            target[grp] = grp[0]
        else:
            home = grp[np.argmax(sizes[grp])]
            target[grp] = home
            target[big] = big
    _, compact = np.unique(target[inv], return_inverse=True)
    return (compact + 1).astype(np.int32)


def _partition(labels: np.ndarray) -> set[frozenset[int]]:
    groups: dict[int, set[int]] = {}
    for idx, label in enumerate(labels.tolist()):
        groups.setdefault(label, set()).add(idx)
    return {frozenset(members) for members in groups.values()}


def test_large_merge_cut_matches_python_reference_and_fastcluster() -> None:
    # Two large pieces (sizes 4 and 3) plus a size-2 satellite merged between low_eps and eps,
    # alongside a separate untouched cluster (size 2).
    n = 11
    square = np.full((n, n), 0.9, dtype=np.float64)
    np.fill_diagonal(square, 0.0)
    groups = [range(0, 4), range(4, 7), range(7, 9), range(9, 11)]
    for grp in groups:
        for i in grp:
            for j in grp:
                if i != j:
                    square[i, j] = 0.10
    # Connect A (0..4), B (4..7), and satellite S (7..9) at 0.35 (above 0.32, below 0.38).
    for i in range(0, 9):
        for j in range(0, 9):
            if square[i, j] > 0.35:
                square[i, j] = 0.35
    condensed = square[np.triu_indices(n, k=1)]

    model = FastCluster(eps=0.38, large_merge_eps=0.32, large_merge_min_size=3)
    tree = model.linkage_matrix(condensed)
    rust_labels = cut_linkage(tree, 0.38, large_merge_eps=0.32, large_merge_min_size=3)
    ref_labels = _python_reference_lmc_piece(tree, 0.38, 0.32, 3)

    assert rust_labels.dtype == np.int32
    assert _partition(rust_labels) == _partition(ref_labels)
    assert _partition(rust_labels) == {
        frozenset({0, 1, 2, 3, 7, 8}),  # satellite {7, 8} attaches to largest piece {0..3}
        frozenset({4, 5, 6}),
        frozenset({9, 10}),
    }
    assert model.fit_transform(condensed).tolist() == rust_labels.tolist()

    # No-op when eps <= large_merge_eps or min_size is higher than the second-largest piece.
    assert cut_linkage(tree, 0.30, large_merge_eps=0.32, large_merge_min_size=3).tolist() == cut_linkage(
        tree, 0.30
    ).tolist()
    assert cut_linkage(tree, 0.38, large_merge_eps=0.32, large_merge_min_size=4).tolist() == cut_linkage(
        tree, 0.38
    ).tolist()


@pytest.mark.parametrize(
    ("low_eps", "min_size"),
    [
        (0.32, None),
        (None, 20),
        (-0.1, 20),
        (1.1, 20),
        (0.32, 1),
        (0.32, True),
    ],
)
def test_large_merge_cut_rejects_invalid_caller_params(low_eps: object, min_size: object) -> None:
    tree = np.array([[0.0, 1.0, 0.1, 2.0]], dtype=np.float64)
    with pytest.raises(ValueError):
        cut_linkage(tree, 0.38, large_merge_eps=low_eps, large_merge_min_size=min_size)  # type: ignore[arg-type]
