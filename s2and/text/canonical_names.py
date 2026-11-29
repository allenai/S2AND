"""Canonical (canonical_v2) name fields and surname families.

The rules live in the Rust extension (``s2and_rust/src/text_compat.rs`` and
``constraints.rs``), the same code that hard constraints, features and subblocking
use. These functions forward to it. The durable contract is in
``docs/canonical_names.md``.
"""

from __future__ import annotations

from functools import cache, lru_cache
from typing import NamedTuple

from s2and import runtime


@cache
def _native():  # noqa: ANN202 - the extension module has no stubs
    """Load the extension on first use, so importing `s2and.text` stays light."""
    return runtime.load_s2and_rust_extension()


SURNAME_VARIANTS_FILENAME = "s2and_surname_variants_canonical.txt"
_COUNT_KEY_ORDER = ("first", "last", "first_last", "last_first_initial")


class CanonicalNameParts(NamedTuple):
    """Canonical (canonical_v2) first/middle/last name fields."""

    first: str
    middle: str
    last: str


CanonicalNameParts.__module__ = "s2and.text"


def canonicalize_name_text(raw: str | None) -> str:
    """Canonicalize a whole name string to spaced canonical_v2 tokens.

    Applies the canonical_v2 character pipeline (invisible-format deletion,
    apostrophe-like deletion, uniform dash separators, transliteration) without
    the first/middle split or title-prefix drop. This is the normalization used
    for canonical middle and last fields, and for artifact generators that
    operate on complete name strings (name tuples, ORCID prefix counts).
    """

    return _native().canonicalize_name_text(raw)


def last_name_allows_joined_initials(last_raw: str | None) -> bool:
    """Return the D9 letter-case guard for one raw last name.

    True when the canonical transliteration of the last name has at least one
    lowercase letter and no more uppercase than lowercase letters.
    """

    return _native().last_name_allows_joined_initials(last_raw)


def canonicalize_name_parts(
    first_raw: str | None,
    middle_raw: str | None,
    last_raw: str | None,
    *,
    last_allows_initials: bool | None = None,
) -> CanonicalNameParts:
    """Canonicalize raw first/middle/last per the canonical_v2 pipeline (docs/canonical_names.md).

    Args:
        first_raw: Raw first name, or ``None``.
        middle_raw: Raw middle name, or ``None``.
        last_raw: Raw last name, or ``None``.
        last_allows_initials: The precomputed ``last_name_allows_joined_initials(last_raw)``
            result. Supply it when canonicalizing a first name apart from its last name.

    Returns:
        The canonical first, middle and last fields.
    """

    return CanonicalNameParts(
        *_native().canonicalize_name_parts(first_raw, middle_raw, last_raw, last_allows_initials=last_allows_initials)
    )


def canonical_name_count_keys(parts: CanonicalNameParts) -> dict[str, str | None]:
    """Build canonical_v2 count keys from canonical fields after gating (D6/D8).

    A None key means no lookup (NaN feature), never a sentinel count. ``first``
    and ``first_last`` require an informative first (string length > 1);
    ``last_first_initial`` requires first and last present and stays
    initial-char semantics.
    """

    keys = _native().canonical_name_count_keys((parts[0], parts[1], parts[2]))
    return {key: keys[key] for key in _COUNT_KEY_ORDER}


def is_cjk_given_name(first_raw: str | None, middle_raw: str | None) -> bool:
    """Return whether a raw given name is written in Han, kana or hangul only.

    The given name is the raw first and middle fields together. It needs at least
    one CJK character, and its other characters must transliterate to no letter.
    """

    return _native().is_cjk_given_name(first_raw, middle_raw)


def cjk_given_name_for_constraint(first_raw: str | None, middle_raw: str | None) -> str | None:
    """Prepare a whole CJK given name for the hard constraint.

    Returns a script tag (H, K or G) followed by the joined transliterated letters,
    an empty string for incomplete CJK evidence, or ``None`` when the given name is
    not CJK. The hard rule compares two values whole only when both are complete
    and share a script; otherwise the ordinary rules apply.
    """

    return _native().cjk_given_name_for_constraint(first_raw, middle_raw)


def canonical_lasts_equivalent(last_a: str, last_b: str) -> bool:
    """Compare-time equivalence for canonical last names.

    Joined and spaced spellings of one surname are equivalent (``ou yang`` ==
    ``ouyang``), and so are listed spelling variants (``muller`` == ``mueller``)
    and Slavic -sky endings; see ``canonical_surname_family``. Blocking groups
    these spellings under one block key, so the last-name constraint must not
    veto them.
    """

    return _native().canonical_lasts_equivalent(last_a, last_b)


@lru_cache(maxsize=1)
def surname_variant_map() -> dict[str, str]:
    """Return the packaged spelling variants of one surname (``mueller`` -> ``muller``).

    The table is compiled into the extension and checked there: sorted
    ``variant,canonical`` lines of lowercase letters, no repeated or self-mapped
    variant, and no chains.
    """

    return _native().surname_variant_map()


def canonical_surname_family(last: str) -> str:
    """Return the compare-time form of a canonical last name.

    Removes spaces, maps a listed spelling variant to its canonical spelling, and
    writes every Slavic -sky ending as -skii. Name counts and features keep the
    stored spelling.
    """

    return _native().canonical_surname_family(last)
