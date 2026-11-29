import unittest
from collections import Counter
from typing import Any

import pytest

from s2and.text import (
    canonicalize_name_parts,
    compute_block,
    detect_language,
    email_prefix_suffix,
    first_names_name_compatible,
    get_text_ngrams,
    get_text_ngrams_words,
    normalize_orcid,
    normalize_orcid_compact,
    normalize_text,
    normalize_title,
    same_prefix_tokens,
)


class TestClusterer(unittest.TestCase):
    def test_normalize_text(self):
        assert "" == normalize_text(None)
        assert "" == normalize_text("")
        assert "text" == normalize_text("TeXt")
        assert "te han zi xt" == normalize_text("te'漢字xt")
        assert "te xt" == normalize_text("te'xt")
        assert "a b" == normalize_text("A1 B-2")

    def test_normalize_title_preserves_identifying_digits(self):
        assert normalize_title("Part 1: Co3O4 in 2025") == "part 1 co3o4 in 2025"
        assert normalize_title("PART-1 / Co3O4") == "part 1 co3o4"
        assert normalize_title(None) == ""

    def test_normalize_orcid_canonicalizes_common_forms(self):
        assert normalize_orcid(" https://orcid.org/0000-0002-1825-0097 ") == "0000-0002-1825-0097"
        assert normalize_orcid("ORCID: 000000021825009x") == "0000-0002-1825-009X"
        assert normalize_orcid_compact("ORCID: 000000021825009x") == "000000021825009X"
        for dash in "-\u2010\u2011\u2012\u2013\u2014\u2212\ufe58\ufe63\uff0d":
            assert normalize_orcid(dash.join(["0000", "0002", "1825", "0097"])) == "0000-0002-1825-0097"
        assert normalize_orcid("https://orcid.org/0000\u20100002\u20101825\u20100097") == "0000-0002-1825-0097"
        assert normalize_orcid("s000-0000-1879-1075X") is None
        assert normalize_orcid("0000-0002-1825") is None
        # Non-ASCII (Unicode) digits are rejected, matching the Rust
        # is_ascii_digit() behavior; only [0-9] count as ORCID digits.
        assert normalize_orcid("٠٠٠٠-٠٠٠٢-1825-009X") is None
        assert normalize_orcid("００００-0002-1825-0097") is None

    def test_canonical_first_cleans_punctuation_and_preserves_dashes(self):
        assert canonicalize_name_parts("!!!", None, None).first == ""
        assert canonicalize_name_parts(" D’Ángelo ", None, None).first == "dangelo"
        assert canonicalize_name_parts("Arif\u2010ullah", None, None)[:2] == ("arif ullah", "")
        assert canonicalize_name_parts("Hua\uff0dli", None, None)[:2] == ("hua li", "")

    def test_canonical_first_preserves_md_as_given_name(self):
        assert canonicalize_name_parts("Md Karim", None, None)[:2] == ("md", "karim")
        assert canonicalize_name_parts("Md", None, None)[:2] == ("md", "")
        assert canonicalize_name_parts("Dr Md Karim", None, None)[:2] == ("md", "karim")

    def test_canonical_first_uses_python_whitespace(self):
        for separator in "\u001c\u001d\u001e\u001f":
            assert canonicalize_name_parts(f"Anne-Marie{separator}Louise", None, None)[:2] == (
                "anne marie",
                "louise",
            )
        for raw in ("Anne-Marie\u001c\u001d\u001e\u001fLouise", "Anne-Marie\u00a0Louise"):
            assert canonicalize_name_parts(raw, None, None)[:2] == ("anne marie", "louise")

    def test_get_text_ngrams(self):
        assert Counter() == get_text_ngrams(None)
        assert Counter() == get_text_ngrams("the")
        assert Counter(
            [
                "hell",
                "ello",
                "hel",
                "ell",
                "llo",
                "he",
                "el",
                "ll",
                "lo",
                "wor",
                "wo",
                "or",
            ]
        ) == get_text_ngrams("hello wor")
        assert Counter(
            [
                "hell",
                "ello",
                "hel",
                "ell",
                "llo",
                "he",
                "el",
                "ll",
                "lo",
                "wor",
                "wo",
                "or",
                "h",
                "e",
                "l",
                "l",
                "o",
                "w",
                "o",
                "r",
            ]
        ) == get_text_ngrams("hello wor", use_unigrams=True)

    def test_get_text_ngrams_words(self):
        assert Counter() == get_text_ngrams_words(None)
        assert Counter() == get_text_ngrams_words("the")
        assert Counter(
            [
                "quick green fox",
                "green fox jumped",
                "quick green",
                "green fox",
                "fox jumped",
                "quick",
                "green",
                "fox",
                "jumped",
            ]
        ) == get_text_ngrams_words("the quick green fox jumped")
        assert get_text_ngrams_words("part 1", drop_short_tokens=False)["1"] == 1

    def test_email_prefix_suffix(self):
        assert email_prefix_suffix("jsmith@mit.edu") == ("jsmith", "mit.edu")
        # Leading/trailing dots are stripped and case lowered; internal dots kept.
        assert email_prefix_suffix("J.Smith@MIT.EDU.") == ("j.smith", "mit.edu")
        for malformed in (
            "jsmith",
            "a@b@c",
            "@",
            "a@",
            "@b",
            "a b@c",
            "a@b c",
            " a@b",
            "a@b ",
            "a\u00a0@b",
            ".@b",
        ):
            assert email_prefix_suffix(malformed) == (None, None)
        for separator in "\u001c\u001d\u001e\u001f":
            assert email_prefix_suffix(f"a{separator}@b") == (None, None)
        assert email_prefix_suffix("a\u001c\u001d\u001e\u001f@b") == (None, None)

    def test_first_name_aliases_are_order_independent(self):
        directed_aliases = {("qi xin", "qadir")}
        assert first_names_name_compatible("qi xin", "qadir", directed_aliases)
        assert first_names_name_compatible("qadir", "qi xin", directed_aliases)

    def test_get_text_ngrams_short_token_filter_decoupled_from_stopwords(self):
        # Reference-author ngrams pass stopwords=None but still drop short tokens.
        with_none = get_text_ngrams("li wu abcd", stopwords=None)
        assert "li" not in with_none
        assert "ab" in with_none
        # With stopwords None vs an (empty) set the result is now identical:
        # the two filters are independent.
        assert with_none == get_text_ngrams("li wu abcd", stopwords=set())
        # Coauthor ngrams opt out so short romanized names still contribute.
        coauthor_style = get_text_ngrams("li wu abcd", stopwords=None, drop_short_tokens=False)
        assert "li" in coauthor_style
        assert "wu" in coauthor_style
        assert "ab" in coauthor_style
        # Providing real stopwords still removes those words too.
        assert "ab" not in get_text_ngrams("abcd efgh", stopwords={"abcd"})

    def test_same_prefix_tokens_empty_is_not_positive_evidence(self):
        assert not same_prefix_tokens("", "alice")
        assert not same_prefix_tokens("", "")
        assert first_names_name_compatible("", "alice", set()) is True

    def test_compute_block(self):
        assert "" == compute_block("")
        assert "text" == compute_block("text")
        assert "t text" == compute_block("tony text")

    def test_detect_language_uses_cld2_reliable_confidence(self):
        import s2and.text as text_module

        def fake_detect(_text: str, **kwargs: Any):
            assert kwargs == {"isPlainText": True}
            return True, None, [("ENGLISH", "en", 92, 0.0)]

        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(text_module.cld2, "detect", fake_detect)
            detection = detect_language("<b>hello world</b>")

        assert detection.is_reliable is True
        assert detection.is_english is True
        assert detection.predicted_language == "en"
        assert detection.language_reliability == pytest.approx(0.92)

    def test_detect_language_keeps_unreliable_known_language_with_zero_reliability(self):
        import s2and.text as text_module

        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(
                text_module.cld2,
                "detect",
                lambda _text, **kwargs: (False, kwargs, [("FRENCH", "fr", 82, 0.0)]),
            )

            detection = detect_language("bonjour monde")

        assert detection.is_reliable is False
        assert detection.is_english is False
        assert detection.predicted_language == "fr"
        assert detection.language_reliability == 0.0

    def test_detect_language_returns_unknown_for_combining_marks_only_text(self):
        # str.isalpha counts general-category Letter (L*) characters only, so a
        # text whose alphabetic-looking characters are all combining vowel signs
        # (Mn, Other_Alphabetic) hits the zero-isalpha early exit. This is the
        # Python reference behavior mirrored by the Rust tests in
        # s2and_rust/src/language_detection.rs.
        detection = detect_language("\u093f\u0941 \u093f")
        assert detection.is_reliable is False
        assert detection.is_english is False
        assert detection.predicted_language == "un"
        assert detection.language_reliability == 0.0


def test_cld2_unexpected_error_propagates(monkeypatch):
    import s2and.text as text_module

    def _raise_type_error(_text: str, **_kwargs: Any):
        raise TypeError("bad cld2 state")

    monkeypatch.setattr(text_module.cld2, "detect", _raise_type_error)

    with pytest.raises(TypeError, match="bad cld2 state"):
        detect_language("hello world")
