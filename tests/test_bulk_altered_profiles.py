"""Bulk Arrow seed policy is independent of altered markers."""

import pytest

from tests.incremental_test_helpers import _dataset, _predict
from tests.incremental_test_helpers import empty_orcid_priors as empty_orcid_priors


@pytest.mark.parametrize(
    ("threshold", "case"), [(None, "seed_disallow"), (2, "query_disallow"), (2, "cross_block"), (2, "ignored_seeds")]
)
def test_bulk_altered_markers_preserve_ordinary_seed_policy(tmp_path, threshold, case):
    """Preserve claims without absorbing unrelated papers."""
    count = 6 if case == "cross_block" else 3
    seeds = {"0": "claimed", "1": "claimed"}
    if case == "cross_block":
        seeds["3"] = "claimed"
    dataset = _dataset([("Ada", "", "Smith")] * count, seeds)
    dataset.altered_cluster_signatures = ["0"]
    blocks = {"one": [str(index) for index in range(count)]}
    if case == "cross_block":
        blocks = {"left": ["0", "1", "2"], "right": ["3", "4", "5"]}
    if case == "seed_disallow":
        dataset.cluster_seeds_disallow = {("0", "1")}
    elif case == "query_disallow":
        dataset.cluster_seeds_disallow = {("0", "2")}
    original_disallows = dataset.cluster_seeds_disallow.copy()
    distance = 0.1 if case == "query_disallow" else 0.9
    # The reunite-only pass attaches unclaimed "ada" records across subblocks. The tiny Arrow gate
    # links at any distance, so it must abstain where classic attachment rejects the distance.
    clusters = _predict(
        tmp_path,
        dataset,
        blocks,
        "arrow",
        threshold=threshold,
        distance=distance,
        gate_link=distance < 0.5,
        altered_cluster_signatures=["0"],
        incremental_dont_use_cluster_seeds=case == "ignored_seeds",
    )

    expected = {frozenset({str(index)}) for index in range(count)}
    if case not in {"seed_disallow", "ignored_seeds"}:
        expected -= {frozenset({"0"}), frozenset({"1"})}
        expected.add(frozenset({"0", "1"}))
    assert {frozenset(members) for members in clusters.values()} == expected
    _assert_partition(clusters, blocks)
    assert dataset.cluster_seeds_require == seeds
    assert dataset.cluster_seeds_disallow == original_disallows
    assert dataset.altered_cluster_signatures == ["0"]


def test_bulk_altered_marker_does_not_bypass_required_component_size_limit(tmp_path):
    dataset = _dataset([("Ada", "", "Smith")] * 4, dict.fromkeys(["0", "1", "2"], "claimed"))
    dataset.altered_cluster_signatures = ["0"]
    blocks = {"one": list(dataset.signatures)}
    with pytest.raises(ValueError, match="component exceeds batching_threshold"):
        _predict(tmp_path, dataset, blocks, "arrow", threshold=2, distance=0.9, altered_cluster_signatures=["0"])


def _assert_partition(clusters, blocks):
    ids = [sid for members in clusters.values() for sid in members]
    assert sorted(ids) == sorted(sid for members in blocks.values() for sid in members)
    assert all(any(set(members) <= set(block) for block in blocks.values()) for members in clusters.values())
