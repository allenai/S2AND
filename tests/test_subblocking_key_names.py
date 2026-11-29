"""The compound first-name subblock keys come from the extension, on every route that needs them."""

from __future__ import annotations

from s2and.model.bulk import _group_subblocking_firsts, _subblocking_firsts
from s2and.subblocking import subblocking_name_parts


def _block(joined_count: int, split_count: int) -> list[tuple[str, str]]:
    return [("hui min", "")] + [("huimin", "")] * joined_count + [("hui", "min x")] * split_count


def test_compound_keys_join_only_on_strong_joined_evidence() -> None:
    # (n_join + 1) must exceed COMPOUND_JOIN_RATIO * (n_split + 1); the boundary itself splits.
    compound_join_ratio = 8  # the extension's COMPOUND_JOIN_RATIO
    boundary = _block(compound_join_ratio - 1, 0)  # 8 > 8 is false
    assert subblocking_name_parts(boundary, 100)[0] == ("hui", "min")
    joined = _block(compound_join_ratio, 0)  # 9 > 8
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


def test_maximum_size_none_middles_and_surrogates_behave_as_before() -> None:
    names = [("hui min", None), ("huimin", None)] * 9 + [("j d", None), ("a", None)]
    joined = ("huimin", None)
    # Any real maximum_size decides like the comparison n_join <= maximum_size.
    for size, expected in ((2**100, joined), (float("inf"), joined), (9, joined), (9.5, joined), (8.9, ("hui", "min"))):
        assert subblocking_name_parts(names, size)[0] == expected, size
    for size in (-5, 0, float("nan")):
        assert subblocking_name_parts(names, size)[0] == ("hui", "min"), size
    # A None middle stays None; single-token names are returned unchanged.
    assert subblocking_name_parts(names, 100)[-2:] == [("j", "d"), ("a", None)]
    # Lone surrogates (escaped JSON) count and join like any other character.
    escaped = [("hui\ud800 min", ""), ("hui\ud800min", "")] * 9 + [("a\udfff", "b\ud800")]
    keys = subblocking_name_parts(escaped, 100)
    assert keys[0] == ("hui\ud800min", "") and keys[-1] == ("a\udfff", "b\ud800")
