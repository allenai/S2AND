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
