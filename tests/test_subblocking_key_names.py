"""The compound first-name subblock keys come from the extension, on every route that needs them."""

from __future__ import annotations

from s2and.model.bulk import _group_subblocking_firsts, _subblocking_firsts
from s2and.subblocking import COMPOUND_JOIN_RATIO, subblocking_name_parts


def _block(joined_count: int, split_count: int) -> list[tuple[str, str]]:
    return [("hui min", "")] + [("huimin", "")] * joined_count + [("hui", "min x")] * split_count


def test_compound_keys_join_only_on_strong_joined_evidence() -> None:
    # (n_join + 1) must exceed COMPOUND_JOIN_RATIO * (n_split + 1); the boundary itself splits.
    assert COMPOUND_JOIN_RATIO == 8
    boundary = _block(7, 0)  # 8 > 8 is false
    assert subblocking_name_parts(boundary, 100)[0] == ("hui", "min")
    joined = _block(8, 0)  # 9 > 8
    assert subblocking_name_parts(joined, 100)[0] == ("huimin", "")
    # The size cap: more joined records than maximum_size keeps the split key.
    assert subblocking_name_parts(joined, 7)[0] == ("hui", "min")
    # All-initial compounds always split, with the other initials before the middle.
    assert subblocking_name_parts([("j d", "t")], 100) == [("j", "d t")]
    assert subblocking_name_parts([("anna", "b")], 100) == [("anna", "b")]


def test_bulk_fallback_routes_use_the_native_rule() -> None:
    # The Python fallbacks in model/bulk.py run when the planner returns no head first names.
    names = _block(8, 0) + [("anna", "")]
    ids = [f"s{i}" for i in range(len(names))]
    firsts = _subblocking_firsts(ids, names, maximum_size=100)
    assert firsts["s0"] == "huimin" and firsts[ids[-1]] == "anna"

    by_id = dict(zip(ids, names, strict=True))
    groups = {"g0": ["s0"], "g1": [ids[-1]]}
    original = {"hui min": ids}
    grouped = _group_subblocking_firsts(groups, original, 3, lambda sids: [by_id[s] for s in sids])
    # The block (10 records) exceeds maximum_size 3, so the compound rule applies; 9 joined
    # records exceed the cap of 3, so "hui min" splits.
    assert grouped == {"s0": "hui", ids[-1]: "anna"}
    small = _group_subblocking_firsts(groups, original, 100, lambda sids: [by_id[s] for s in sids])
    # At or below maximum_size the block is not subblocked and keeps canonical first names.
    assert small == {"s0": "hui min", ids[-1]: "anna"}
