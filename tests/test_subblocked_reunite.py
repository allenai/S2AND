"""Reunite-only: no-middle dead-end records that the size cap cut across subblocks."""

import pytest

from s2and.model import (
    _ARROW_ATTACH_BLOCK_STATE,
    _ARROW_ATTACH_NAME_CHECK_EXEMPT,
    _ARROW_BULK_DISTANCE_OVERRIDES,
    Clusterer,
)
from tests.incremental_test_helpers import _dataset, _predict
from tests.incremental_test_helpers import empty_orcid_priors as empty_orcid_priors

WEI = ("Wei", "", "Wang")
WEI_MIN = ("Wei", "Min", "Wang")
WEN = ("Wen", "", "Wang")
HAO = ("Hao", "", "Wang")
HAO_XU = ("Hao", "Xu", "Wang")
# With a cap of 3, the nine "Wei" records without a middle name are a no-middle dead-end bucket. The
# graph fallback cuts it into the pieces 0-2, 3-5 and 6-8. "Wei Min" (9-12) is not marked; its
# pieces are 10-12 and 9.
NAMES = [WEI] * 9 + [WEI_MIN] * 4 + [WEN]
NO_MIDDLE = {str(index) for index in range(9)}


def _partition(clusters):
    return {frozenset(members) for members in clusters.values()}


def _assert_partition(clusters, signature_ids):
    members = [signature_id for cluster in clusters.values() for signature_id in cluster]
    assert sorted(members) == sorted(signature_ids)


def _without_reunite(monkeypatch):
    """Make the step a no-op, which is the behavior before the step existed."""
    monkeypatch.setattr(Clusterer, "_reunite_no_middle_dead_ends", lambda self, pred_clusters, **kwargs: pred_clusters)


def _record_attach_calls(monkeypatch):
    """Record each sequential attachment pass: its query groups, visible clusters and result."""
    calls = []
    original = Clusterer._predict_subblocked_single_letter_groups_from_arrow

    def record(self, groups, *, pred_clusters, **kwargs):
        call = {
            "groups": {key: list(members) for key, members in groups.items()},
            "visible": {key: list(members) for key, members in pred_clusters.items()},
        }
        call["result"] = original(self, groups, pred_clusters=pred_clusters, **kwargs)
        # A pass without groups returns its input unchanged.
        if groups:
            calls.append(call)
        return call["result"]

    monkeypatch.setattr(Clusterer, "_predict_subblocked_single_letter_groups_from_arrow", record)
    return calls


def _record_incremental_seeds(monkeypatch):
    """Record the seed map and attach context that each incremental call receives."""
    seen = []
    original = Clusterer.predict_incremental_from_arrow

    def record(self, block_signatures, arrow_dataset, **kwargs):
        seen.append(
            {
                "queries": [str(signature_id) for signature_id in block_signatures],
                "seeds": {str(key) for key in kwargs["cluster_seeds_require"]},
                "name_check_exempt": _ARROW_ATTACH_NAME_CHECK_EXEMPT.get(),
                "bulk_distance_overrides": _ARROW_BULK_DISTANCE_OVERRIDES.get(),
                "attachment_state": _ARROW_ATTACH_BLOCK_STATE.get(),
            }
        )
        return original(self, block_signatures, arrow_dataset, **kwargs)

    monkeypatch.setattr(Clusterer, "predict_incremental_from_arrow", record)
    return seen


def test_reunite_never_shows_clusters_with_unmarked_records(tmp_path, monkeypatch):
    """Required members are not marked, so their bulk cluster stays hidden and unchanged."""
    dataset = _dataset(NAMES, {"3": "claimed", "4": "claimed"})
    blocks = {"w wang": list(dataset.signatures)}
    calls = _record_attach_calls(monkeypatch)
    seen = _record_incremental_seeds(monkeypatch)

    clusters = _predict(tmp_path / "reunite", dataset, blocks, "arrow")

    _assert_partition(clusters, blocks["w wang"])
    marked = NO_MIDDLE - {"3", "4"}
    [call] = calls
    visible = {signature_id for members in call["visible"].values() for signature_id in members}
    queries = {signature_id for members in call["groups"].values() for signature_id in members}
    reunited = {signature_id for members in call["result"].values() for signature_id in members}
    assert visible | queries <= marked
    assert reunited <= marked
    assert all(call_seen["seeds"] <= marked and set(call_seen["queries"]) <= marked for call_seen in seen)
    # Record 5 is marked, but bulk put it with the required pair, so its cluster is hidden.
    assert _partition(clusters) == {
        frozenset({"0", "1", "2", "6", "7", "8"}),
        frozenset({"3", "4", "5"}),
        frozenset({"10", "11", "12"}),
        frozenset({"9"}),
        frozenset({"13"}),
    }


def test_required_group_across_pieces_is_never_marked_or_split(tmp_path, monkeypatch):
    """Packing moves the required pair into the first piece; its repair parts are the pieces."""
    dataset = _dataset(NAMES, {"0": "claimed", "6": "claimed"})
    blocks = {"w wang": list(dataset.signatures)}
    calls = _record_attach_calls(monkeypatch)

    clusters = _predict(tmp_path, dataset, blocks, "arrow")

    _assert_partition(clusters, blocks["w wang"])
    [call] = calls
    # The largest piece (3-5) keeps its bulk cluster as the seed, although the part with 2 sorts first.
    assert _partition(call["visible"]) == {frozenset({"3", "4", "5"})}
    assert [set(members) for members in call["groups"].values()] == [{"2"}, {"7", "8"}]
    assert _predict(tmp_path / "repeat", dataset, blocks, "arrow") == clusters
    assert _partition(clusters) == {
        frozenset({"0", "1", "6"}),
        frozenset({"2", "3", "4", "5", "7", "8"}),
        frozenset({"10", "11", "12"}),
        frozenset({"9"}),
        frozenset({"13"}),
    }


def test_reunite_works_on_each_dead_end_alone(tmp_path, monkeypatch):
    """A second dead end ("hao") neither sees nor joins the "wei" clusters, and an uncut bucket stays."""
    hao_count = 6
    dataset = _dataset([WEI] * 9 + [WEI_MIN] * 4 + [HAO] * hao_count + [HAO_XU], {})
    blocks = {"w wang": list(dataset.signatures)}
    hao = {str(index) for index in range(13, 13 + hao_count)}
    calls = _record_attach_calls(monkeypatch)

    clusters = _predict(tmp_path / "reunite", dataset, blocks, "arrow")

    _assert_partition(clusters, blocks["w wang"])
    assert _partition(clusters) == {
        frozenset(NO_MIDDLE),
        frozenset(hao),
        frozenset({"10", "11", "12"}),
        frozenset({"9"}),
        frozenset({str(13 + hao_count)}),
    }
    wei_call = {"visible": {frozenset({"0", "1", "2"})}, "groups": [{"3", "4", "5"}, {"6", "7", "8"}]}
    hao_call = {"visible": {frozenset({"13", "14", "15"})}, "groups": [{"16", "17", "18"}]}
    # One pass per cut bucket, in bucket order. Each pass sees only the clusters of its bucket.
    assert [
        {"visible": _partition(call["visible"]), "groups": [set(members) for members in call["groups"].values()]}
        for call in calls
    ] == [hao_call, wei_call]


@pytest.mark.parametrize("constraint_source", ["dataset_disallow", "partial_supervision"])
def test_reunite_keeps_disallows(tmp_path, constraint_source):
    dataset = _dataset(NAMES, {})
    kwargs = {}
    if constraint_source == "dataset_disallow":
        dataset.cluster_seeds_disallow = {("0", "6")}
    else:
        kwargs["partial_supervision"] = {("0", "6"): 10000.0}
    blocks = {"w wang": list(dataset.signatures)}

    clusters = _predict(tmp_path, dataset, blocks, "arrow", **kwargs)

    _assert_partition(clusters, blocks["w wang"])
    assert not any({"0", "6"} <= set(members) for members in clusters.values())
    # The promoted linker decides each query alone.
    assert _partition(clusters) == {
        frozenset(NO_MIDDLE - {"6"}),
        frozenset({"6"}),
        frozenset({"10", "11", "12"}),
        frozenset({"9"}),
        frozenset({"13"}),
    }


def test_arrow_reunite_runs_with_the_attach_name_checks(tmp_path, monkeypatch):
    """The reunite pass uses the same name checks and bulk distance semantics as initial-only attachment."""
    dataset = _dataset(NAMES + [("W", "", "Wang")], {"9": "claimed", "10": "claimed"})
    blocks = {"w wang": list(dataset.signatures)}
    seen = _record_incremental_seeds(monkeypatch)

    _predict(tmp_path, dataset, blocks, "arrow")

    reunite_calls = [call for call in seen if set(call["queries"]) <= NO_MIDDLE]
    initial_calls = [call for call in seen if call["queries"] == ["14"]]
    assert len(reunite_calls) == 2 and len(initial_calls) == 1
    # A non-None set turns the checks on. No required member is visible in the reunite pass.
    assert all(call["name_check_exempt"] == frozenset() for call in reunite_calls)
    assert initial_calls[0]["name_check_exempt"] == frozenset({"9", "10"})
    assert all(call["bulk_distance_overrides"] is True for call in seen)


def test_reunite_joins_only_marked_pieces_before_initial_attachment(tmp_path, monkeypatch):
    dataset = _dataset(NAMES + [("W", "", "Wang")], {})
    blocks = {"w wang": list(dataset.signatures)}
    calls = _record_attach_calls(monkeypatch)
    seen = _record_incremental_seeds(monkeypatch)

    clusters = _predict(tmp_path, dataset, blocks, "arrow")

    _assert_partition(clusters, blocks["w wang"])
    reunite_call, initial_call = calls
    # Keep the first piece as the seed for both other marked pieces.
    assert _partition(reunite_call["visible"]) == {frozenset({"0", "1", "2"})}
    assert [set(members) for members in reunite_call["groups"].values()] == [{"3", "4", "5"}, {"6", "7", "8"}]
    assert [members for members in initial_call["groups"].values()] == [["14"]]
    assert len(seen) == 3
    assert seen[0]["attachment_state"] is not None
    assert all(call["attachment_state"] is seen[0]["attachment_state"] for call in seen)
    assert _partition(initial_call["visible"]) == {
        frozenset(NO_MIDDLE),
        frozenset({"10", "11", "12"}),
        frozenset({"9"}),
        frozenset({"13"}),
    }


@pytest.mark.parametrize(
    "names",
    [
        pytest.param([WEI, WEN, ("Wu", "", "Wang"), ("Wang", "", "Wang")], id="no-dead-end"),
        pytest.param([WEI] * 3 + [WEI_MIN] + [HAO] * 3 + [HAO_XU], id="two-dead-ends-each-in-one-piece"),
    ],
)
def test_reunite_is_a_no_op_without_marked_clusters_in_two_pieces(tmp_path, monkeypatch, names):
    dataset = _dataset(names, {})
    blocks = {"w wang": list(dataset.signatures)}
    calls = _record_attach_calls(monkeypatch)

    clusters = _predict(tmp_path / "reunite", dataset, blocks, "arrow")
    assert calls == []

    _without_reunite(monkeypatch)
    before = _predict(tmp_path / "before", dataset, blocks, "arrow")
    assert clusters == before
