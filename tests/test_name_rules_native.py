"""The public name-rule API forwards to Rust with today's Python behavior.

These pin the binding: reading arguments passed versus omitted, empty versus missing
readings, alias direction and case, the ORCID-join shape with empty surnames, and the
field boundary of spelled readings.
"""

from __future__ import annotations

from s2and.text import (
    CanonicalNameParts,
    NameRules,
    canonical_names_conflict,
    canonicalize_name_parts,
    first_names_name_compatible,
    given_name_for_constraint,
    joined_initials_match,
    name_rules,
    spelled_reading_forms,
    surname_variant_map,
)


def _parts(first: str, middle: str | None, last: str) -> tuple[CanonicalNameParts, str | None]:
    return canonicalize_name_parts(first, middle, last), given_name_for_constraint(first, middle)


def test_cjk_readings_decide_only_when_passed() -> None:
    (a, given_a), (b, given_b) = _parts("重喜", None, "Sato"), _parts("重郷", None, "Sato")
    assert given_a and given_b and given_a[0] == given_b[0] == "H"
    assert canonical_names_conflict(a, b, frozenset(), cjk_given_names=(given_a, given_b))
    # Without the readings the transliterated first names share a prefix.
    assert canonical_names_conflict(a, b, frozenset()) is canonical_names_conflict(
        a, b, frozenset(), cjk_given_names=(None, None)
    )


def test_incomplete_and_missing_readings_use_the_ordinary_rule() -> None:
    name = CanonicalNameParts("zhong", "", "sato")
    assert not canonical_names_conflict(name, name, frozenset(), cjk_given_names=("", "Hzhongxi"))
    assert not canonical_names_conflict(name, name, frozenset(), cjk_given_names=(None, "Hzhongxi"))


def test_equal_readings_still_need_equivalent_surnames() -> None:
    (a, given_a), (b, given_b) = _parts("重喜", None, "Sato"), _parts("重喜", None, "Suzuki")
    assert given_a == given_b
    assert canonical_names_conflict(a, b, frozenset(), cjk_given_names=(given_a, given_b))


def test_cross_script_readings_fall_back_to_the_ordinary_rule() -> None:
    (a, given_a), (b, given_b) = _parts("たろう", None, "Sato"), _parts("太郎", None, "Sato")
    assert given_a and given_b and given_a[0] != given_b[0]
    assert canonical_names_conflict(a, b, frozenset(), cjk_given_names=(given_a, given_b)) == (
        canonical_names_conflict(a, b, frozenset())
    )


def test_aliases_are_symmetric_and_case_sensitive() -> None:
    aliases = {("Bill", "William")}
    assert first_names_name_compatible("Bill", "William", aliases)
    assert first_names_name_compatible("William", "Bill", aliases)
    assert first_names_name_compatible("William", "Bill", {("William", "Bill")})
    assert not first_names_name_compatible("bill", "william", aliases)
    assert not first_names_name_compatible("bill", "william", set())
    # The full rule still rejects different first initials, alias or not.
    assert canonical_names_conflict(
        CanonicalNameParts("Bill", "", "x"), CanonicalNameParts("William", "", "x"), aliases
    )


def test_missing_first_names_are_compatible() -> None:
    assert first_names_name_compatible("", "william", set())
    assert first_names_name_compatible(" ", "william", set())


def test_orcid_join_shape_compares_empty_surnames() -> None:
    rules = name_rules(frozenset())
    assert not canonical_names_conflict(CanonicalNameParts("anna", "", ""), CanonicalNameParts("anna", "m", ""), rules)
    assert canonical_names_conflict(CanonicalNameParts("anna", "", ""), CanonicalNameParts("anna", "", "li"), rules)


def test_name_rules_object_is_reused_and_matches_a_plain_set() -> None:
    aliases = frozenset({("bill", "william")})
    rules = name_rules(aliases)
    assert isinstance(rules, NameRules) and name_rules(rules) is rules
    left, right = CanonicalNameParts("bill", "", "smith"), CanonicalNameParts("william", "", "smith")
    assert canonical_names_conflict(left, right, rules) == canonical_names_conflict(left, right, aliases)


def test_spelled_readings_split_only_middle_tokens() -> None:
    parts, value = _parts("Dr IP", None, "Wells")
    assert (parts.first, parts.middle, value) == ("ip", "", "Sip")
    assert spelled_reading_forms(parts, value) == ("Ji",)
    spelled = CanonicalNameParts("johanna", "ip", "wells")
    assert spelled_reading_forms(spelled, "Sip") == ("Jjip",)
    assert joined_initials_match("Jjip", spelled, "Sip")
    assert isinstance(spelled_reading_forms(spelled), tuple)


def test_surname_variant_map_is_the_checked_packaged_table() -> None:
    variants = surname_variant_map()
    assert variants["mueller"] == "muller"
    assert not set(variants) & set(variants.values())
