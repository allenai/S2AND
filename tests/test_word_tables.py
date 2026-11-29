"""The name word tables have one definition, in the Rust extension; pin their exact members."""

from __future__ import annotations

from s2and.runtime import load_s2and_rust_extension
from s2and.text import DROPPED_AFFIXES, NAME_PREFIXES

# "md" is deliberately not a prefix: it is a common South Asian given-name abbreviation.
EXPECTED_NAME_PREFIXES = {"dr", "prof", "professor", "mr", "miss", "mrs", "ms", "mx", "sir", "phd", "doctor"}
EXPECTED_DROPPED_AFFIXES = {
    "ab", "am", "ap", "abu", "al", "auf", "aus", "bar", "bath", "bat", "bet", "bint", "dall",
    "dalla", "das", "de", "degli", "del", "dell", "della", "dem", "den", "der", "di", "do", "dos",
    "ds", "du", "el", "ibn", "im", "jr", "la", "las", "le", "los", "mac", "mc", "mhic", "mic",
    "ter", "und", "van", "vom", "von", "zu", "zum", "zur",
}  # fmt: skip


def test_word_tables_have_the_reviewed_members() -> None:
    assert len(EXPECTED_NAME_PREFIXES) == 11 and len(EXPECTED_DROPPED_AFFIXES) == 48
    assert set(NAME_PREFIXES) == EXPECTED_NAME_PREFIXES
    assert set(DROPPED_AFFIXES) == EXPECTED_DROPPED_AFFIXES


def test_python_tables_equal_the_extension_constants() -> None:
    native = load_s2and_rust_extension()
    assert set(native.NAME_PREFIXES) == set(NAME_PREFIXES)
    assert len(native.DROPPED_AFFIXES) == 48
    assert set(native.DROPPED_AFFIXES) == set(DROPPED_AFFIXES)
