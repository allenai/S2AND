"""Compare canonical names for clustering constraints.

The hard name rule lives in the Rust extension (``s2and_rust/src/constraints.rs``),
the same code that hard constraints use. ``NameRules`` holds one set of first-name
aliases: build it once where the aliases are resolved and pass it to the comparison
functions, which also accept a plain alias set (built per call, for tests and
one-off callers).
"""

from __future__ import annotations

from collections.abc import Set
from functools import cache
from typing import TYPE_CHECKING, Any

from .canonical_names import CanonicalNameParts, _native, _tolerant

if TYPE_CHECKING:
    NameRules = Any


def __getattr__(name: str) -> Any:
    # `NameRules` is the extension class; reading it loads the extension.
    if name == "NameRules":
        return _native().NameRules
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


AliasSet = Set[tuple[str, str]]


class ResolvedAliasSet(frozenset):
    """A request's resolved alias pairs, carrying the native rules built from them.

    The rules live exactly as long as this set: a request resolves its aliases once, every
    pass reuses the same object, and both are released with the request.
    """

    __slots__ = ("_rules",)

    def __reduce__(self) -> tuple[type[ResolvedAliasSet], tuple[frozenset[tuple[str, str]]]]:
        # Pickle only the pairs; the native rules are rebuilt on first use after loading.
        return (type(self), (frozenset(self),))


def _new_rules(name_tuples: AliasSet) -> NameRules:
    """Build native rules from alias pairs (about 1.7 ms for the packaged table)."""
    return _native().NameRules(name_tuples)


@cache
def _packaged_rules() -> NameRules:
    """The packaged alias table's rules, built once and kept for the process."""
    from s2and.name_tuple_artifact import load_packaged_name_tuple_artifact

    return _new_rules(load_packaged_name_tuple_artifact().pairs)


def _is_packaged(name_tuples: AliasSet) -> bool:
    from s2and.name_tuple_artifact import is_packaged_name_tuple_pairs

    return is_packaged_name_tuple_pairs(name_tuples)


def build_name_rules(name_tuples: NameRules | AliasSet) -> NameRules:
    """Return ``name_tuples`` as a ``NameRules``.

    A ``NameRules`` is returned unchanged. The packaged alias table maps to rules owned by the
    process. A ``ResolvedAliasSet`` builds its rules once and keeps them on itself. Any other
    alias set builds new rules on each call, so hot callers resolve their aliases first
    (``name_tuples_for_incremental_rules``) or pass a ``NameRules``.
    """

    if isinstance(name_tuples, _native().NameRules):
        return name_tuples
    if isinstance(name_tuples, frozenset) and _is_packaged(name_tuples):
        return _packaged_rules()
    if isinstance(name_tuples, ResolvedAliasSet):
        try:
            return name_tuples._rules
        except AttributeError:
            rules = _new_rules(name_tuples)
            object.__setattr__(name_tuples, "_rules", rules)
            return rules
    return _new_rules(name_tuples)


def is_joined_reading(value: str | None) -> bool:
    """Return whether a ``given_name_for_constraint`` value is a joined-initials reading."""
    return bool(value) and value[0] in "JW"  # type: ignore[index]


def joined_initials_for_constraint(first_raw: str | None, middle_raw: str | None) -> str | None:
    """Return the joined-initials reading of a raw given name, or None.

    "Ka" (no middle name) reads "Jka", meaning K. A.; "MArfan" reads "Wm arfan",
    meaning M. Arfan. A pair verdict changes only when the other name spells exactly
    these initials (see ``joined_initials_match``).
    """
    return _tolerant(_native().joined_initials_for_constraint, first_raw, middle_raw)


def spelled_middle_initials_for_constraint(first_raw: str | None, middle_raw: str | None) -> str | None:
    """Return "S" plus the middle initials of a name with a joined-capitals middle, or None.

    "Johanna IP" gives "Sip": canonical names keep "IP" as the one token "ip".
    """
    return _tolerant(_native().spelled_middle_initials_for_constraint, first_raw, middle_raw)


def given_name_for_constraint(first_raw: str | None, middle_raw: str | None) -> str | None:
    """Return the CJK given-name value, else a joined-initials value, else None.

    The values never overlap: CJK given names are not ASCII, joined-initials readings
    have no middle name, and spelled middle initials need one.
    """
    return _tolerant(_native().given_name_for_constraint, first_raw, middle_raw)


def spell_middle_initials(name: CanonicalNameParts, value: str | None) -> CanonicalNameParts:
    """Split a joined-capitals middle back into initials for the name rule.

    With an S value from ``spelled_middle_initials_for_constraint``, "johanna ip"
    becomes "johanna i p". Other names return unchanged.
    """
    if not value or value[0] != "S":
        return name
    middle = _native().spell_middle(name.middle, value)
    return name if middle == name.middle else name._replace(middle=middle)


def spelled_reading_forms(other: CanonicalNameParts, other_value: str | None = None) -> tuple[str, ...]:
    """Return the joined-initials readings that a name spells exactly, at most two.

    An ``other_value`` with tag S splits the joined middle back into initials first;
    only middle tokens are split.
    """
    return tuple(_native().spelled_reading_forms(other.first, other.middle, other_value))


def joined_initials_match(reading: str, other: CanonicalNameParts, other_value: str | None = None) -> bool:
    """Return whether a joined-initials reading spells the other name exactly.

    For example "Jka" spells "Kristan Allan" but not "Kristian"; see ``spelled_reading_forms``.
    """
    return _native().joined_initials_match(reading, other.first, other.middle, other_value)


def same_prefix_tokens(a: str, b: str) -> bool:
    """Symmetric multi-token "startswith" on normalized, space-separated names.

    True when, for every aligned pair of tokens up to the shorter list, one token is
    a prefix of the other. An empty name matches nothing.
    """
    return _native().same_prefix_tokens(a, b)


def canonical_name_tuple_pair(first_a: str, first_b: str) -> tuple[str, str]:
    """Return the order-independent storage key for one first-name alias."""

    return (first_a, first_b) if first_a <= first_b else (first_b, first_a)


def first_names_name_compatible(first_a: str, first_b: str, name_tuples: NameRules | AliasSet) -> bool:
    """Return canonical first-name compatibility.

    Two canonical first fields are compatible when either is missing, when they are
    prefix-compatible per ``same_prefix_tokens``, or when the pair is a curated alias.
    """

    return build_name_rules(name_tuples).first_names_compatible(first_a, first_b)


def constraint_middle_tokens(first_a: str, middle_a: str, first_b: str, middle_b: str) -> tuple[list[str], list[str]]:
    """Return the middle-name tokens that the hard name constraint compares.

    Uncovered later tokens of a dash-bound first name come before the middle-name
    tokens. Call this function only for compatible first names.
    """

    return _native().constraint_middle_tokens(first_a, middle_a, first_b, middle_b)


def middle_names_conflict(middle_a: list[str], middle_b: list[str]) -> bool:
    """Return whether two middle-name token lists violate the hard name rule."""

    return _native().middle_names_conflict(list(middle_a), list(middle_b))


def canonical_names_conflict(
    name_a: CanonicalNameParts,
    name_b: CanonicalNameParts,
    name_tuples: NameRules | AliasSet,
    *,
    cjk_given_names: tuple[str | None, str | None] = (None, None),
) -> bool:
    """Return whether two canonical names violate the hard name constraint.

    The name part of the Rust hard constraint: last names, CJK given names, first
    initials, first-name compatibility and effective middle names, with the
    joined-initials reading. Seed, explicit disallow and ORCID rules are not part of it.

    Args:
        name_a: Canonical name parts of one record.
        name_b: Canonical name parts of the other record.
        name_tuples: A ``NameRules``, or canonical first-name alias pairs.
        cjk_given_names: Results of ``given_name_for_constraint`` in pair order: whole
            CJK given names or joined-initials readings.

    Returns:
        True when the two names cannot belong to the same person.
    """

    given_a, given_b = cjk_given_names
    return build_name_rules(name_tuples).names_conflict(
        name_a[0], name_a[1], name_a[2], given_a, name_b[0], name_b[1], name_b[2], given_b
    )
