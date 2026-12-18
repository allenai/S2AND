"""Normalize text, language, and identifiers."""

import re
from functools import cache
from typing import Any, NamedTuple

from s2and import runtime

DASH_CHARS = "-\u2010\u2011\u2012\u2013\u2014\u2212\ufe58\ufe63\uff0d"


NAME_DASH_CHARS = frozenset(DASH_CHARS)


ORCID_DASH_CLASS = re.escape(DASH_CHARS)


# Finds ORCID tokens in free text (spans for redaction, full matches for validation). It is the
# span form of the Rust rule behind `normalize_orcid` (s2and_rust/src/orcid.rs): ASCII digits only
# ([0-9], not \d), optional dashes from DASH_CHARS, no digit or "x" on either side.
# tests/test_text.py keeps the first match equal to `normalize_orcid`.
ORCID_PATTERN = re.compile(
    rf"(?i)(?<![0-9x])"
    rf"[0-9]{{4}}[{ORCID_DASH_CLASS}]?"
    rf"[0-9]{{4}}[{ORCID_DASH_CLASS}]?"
    rf"[0-9]{{4}}[{ORCID_DASH_CLASS}]?"
    rf"[0-9]{{3}}[0-9x](?![0-9x])"
)


# Stop-words list must be updated for citations title/abstract related information
STOPWORDS = set(
    [
        "i",
        "me",
        "my",
        "myself",
        "we",
        "our",
        "ours",
        "ourselves",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
        "he",
        "him",
        "his",
        "himself",
        "she",
        "her",
        "hers",
        "herself",
        "it",
        "its",
        "itself",
        "they",
        "them",
        "their",
        "theirs",
        "themselves",
        "what",
        "which",
        "who",
        "whom",
        "this",
        "that",
        "these",
        "those",
        "am",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "having",
        "do",
        "does",
        "did",
        "doing",
        "a",
        "an",
        "the",
        "and",
        "but",
        "if",
        "or",
        "because",
        "as",
        "until",
        "while",
        "of",
        "at",
        "by",
        "for",
        "with",
        "about",
        "against",
        "between",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "to",
        "from",
        "up",
        "down",
        "in",
        "out",
        "on",
        "off",
        "over",
        "under",
        "again",
        "further",
        "then",
        "once",
        "here",
        "there",
        "when",
        "where",
        "why",
        "how",
        "all",
        "any",
        "both",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "no",
        "nor",
        "not",
        "only",
        "own",
        "same",
        "so",
        "than",
        "too",
        "very",
        "s",
        "t",
        "can",
        "will",
        "just",
        "don",
        "should",
        "now",
    ]
)


# Filter low-evidence shared words before counting affiliation tokens.
AFFILIATIONS_STOP_WORDS = STOPWORDS.union(
    {
        "academy",
        "biology",
        "center",
        "centre",
        "china",
        "college",
        "department",
        "division",
        "engineering",
        "hospital",
        "institute",
        "korea",
        "lab",
        "laboratory",
        "medical",
        "medicine",
        "national",
        "organization",
        "republic",
        "research",
        "school",
        "science",
        "sciences",
        "university",
    }
)


VENUE_STOP_WORDS = STOPWORDS.union(
    {
        "proceedings",
        "journal",
        "conference",
        "transactions",
        "international",
        "society",
        "letters",
        "official",
        "research",
        "association",
    }
)


class LanguageDetection(NamedTuple):
    """CLD2 language detection result used by pairwise language features."""

    is_reliable: bool
    is_english: bool
    predicted_language: str
    language_reliability: float


LanguageDetection.__module__ = "s2and.text"


def _unknown_language_detection() -> LanguageDetection:
    """Return the normalized unknown-language detection result."""

    return LanguageDetection(False, False, "un", 0.0)


@cache
def _native():  # noqa: ANN202 - the extension module has no stubs
    """Load the extension on first use, so importing `s2and.text` stays light."""
    return runtime.load_s2and_rust_extension()


# A lone surrogate (from an escaped JSON string) cannot cross into Rust. The removed Python
# normalizers read it as a separator and CLD2 rejected it, so do the same.
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def detect_language(text: str | None) -> LanguageDetection:
    """Detect title language with CLD2 only (the extension's vendored CLD2, plain-text mode).

    `predicted_language` is CLD2's top language code when known, even if CLD2
    does not mark the detection reliable. `language_reliability` is the CLD2
    top-language percent divided by 100, but only when CLD2 reports the top
    language as reliable and known; otherwise it is 0.0. Text of one word or
    less, text without letters, and text CLD2 rejects (control characters,
    lone surrogates) is unknown.
    """

    try:
        is_reliable, predicted_language, language_reliability = _native().detect_language(text)
    except UnicodeEncodeError:
        return _unknown_language_detection()
    if predicted_language == "un":
        return _unknown_language_detection()
    return LanguageDetection(
        is_reliable=bool(is_reliable),
        is_english=predicted_language == "en",
        predicted_language=predicted_language,
        language_reliability=float(language_reliability),
    )


def normalize_text(text: str | None) -> str:
    """Normalize free text such as venues, affiliations, and suffixes.

    Author names use ``canonicalize_name_parts`` instead. This normalizer keeps
    the trained model's text features stable: it replaces apostrophes with
    spaces rather than deleting them. The rule lives in the Rust extension, the
    same code the featurizer applies to Arrow text.

    Args:
        text: Raw text, or ``None``.

    Returns:
        Lowercase ASCII letters separated by single spaces.
    """
    try:
        return _native().normalize_text(text)
    except UnicodeEncodeError:
        return _native().normalize_text(_LONE_SURROGATE.sub(" ", text or ""))


def normalize_title(text: str | None) -> str:
    """Normalize publication titles while preserving identifying digits.

    Person-name normalization intentionally removes digits. Titles have a
    different contract: section numbers, years, and formula subscripts such as
    ``Co3O4`` are evidence and must survive normalization.

    Args:
        text: Raw publication title, or ``None``.

    Returns:
        Lowercase transliterated title containing only ASCII letters, digits,
        and single spaces.
    """
    try:
        return _native().normalize_title(text)
    except UnicodeEncodeError:
        return _native().normalize_title(_LONE_SURROGATE.sub(" ", text or ""))


def _orcid_text(value: Any) -> str:
    # Lone surrogates cannot cross into Rust; U+E000 is neither a digit nor "x", so the ORCID
    # boundaries around it are unchanged.
    return _LONE_SURROGATE.sub("\ue000", str(value))


def normalize_orcid(value: Any) -> str | None:
    """Return the first valid ORCID in ``str(value)``, hyphenated, or None.

    The rule lives in the Rust extension (``s2and_rust/src/orcid.rs``), the same code that reads
    Arrow ORCIDs. ``ORCID_PATTERN`` finds the same tokens in free text; tests keep the two equal.
    """

    if value is None:
        return None
    return _native().normalize_orcid(_orcid_text(value))


def normalize_orcid_compact(value: Any) -> str | None:
    """Return the first valid ORCID in ``str(value)`` as 16 characters without dashes, or None."""

    if value is None:
        return None
    return _native().normalize_orcid_compact(_orcid_text(value))


def email_prefix_suffix(email: str) -> tuple[str | None, str | None]:
    """Return normalized email components, or missing values when malformed.

    A valid feature input has exactly one ``@``, nonempty local and domain
    components after edge-dot normalization, and no whitespace. Malformed
    values return ``(None, None)`` so neither exact-match feature can become
    positive evidence. The rule is the extension's ``email_parts``, which pair
    email features use.
    """
    if not isinstance(email, str):
        # As before: objects without a str-compatible partition (None, bytes) raise here, and
        # string-like objects such as UserString are read as their text.
        email.partition("@")
        email = str(email)
    surrogates = _LONE_SURROGATE.findall(email)
    if not surrogates:
        parts = _native().email_parts(email)
        return (None, None) if parts is None else parts
    # Lone surrogates cannot cross into Rust. They all take one private-use character absent from
    # the email (no case mapping, not whitespace, not "@" or "."), and the returned parts get the
    # original surrogates back in encounter order. Only an email holding every candidate private-use
    # character (over 137,000 distinct characters) cannot be handled.
    marker = next(
        (chr(code) for code in (*range(0xF0000, 0x10FFFE), *range(0xE000, 0xF900)) if chr(code) not in email),
        None,
    )
    if marker is None:
        raise ValueError("email holds every private-use stand-in for its lone surrogates")
    parts = _native().email_parts(_LONE_SURROGATE.sub(marker, email))
    if parts is None:
        return None, None
    pending = iter(surrogates)
    return tuple("".join(next(pending) if character == marker else character for character in part) for part in parts)  # type: ignore[return-value]


def __getattr__(name: str) -> Any:
    # The name word tables live in the extension (`s2and.text` publishes them too); reading one
    # loads the extension, so importing this module alone does not.
    if name in ("DROPPED_AFFIXES", "NAME_PREFIXES"):
        from . import __getattr__ as package_getattr

        return package_getattr(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
