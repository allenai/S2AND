import unittest

import pytest

from s2and.text import (
    canonicalize_name_parts,
    detect_language,
    email_prefix_suffix,
    first_names_name_compatible,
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
        assert normalize_orcid(1234567890123456) == "1234-5678-9012-3456"
        assert normalize_orcid("\ud800" + "0000-0002-1825-0097") == "0000-0002-1825-0097"
        assert normalize_orcid(None) is None and normalize_orcid_compact(None) is None

    def test_orcid_pattern_finds_what_normalize_orcid_reads(self):
        # The regex is the span form of the native rule; its first match must normalize to the
        # same ORCID, and text without a match must have none.
        import random

        from s2and.text import ORCID_PATTERN

        rng = random.Random(7)
        alphabet = "0123456789xX-‐−  /:.ab٠"
        samples = ["".join(rng.choice(alphabet) for _ in range(rng.randint(12, 28))) for _ in range(20000)]

        from s2and.text.normalize import DASH_CHARS

        def orcid_like() -> str:
            # Valid-shaped ids with mixed dashes or spaces, x/X check characters and junk around.
            digits = "".join(rng.choice("0123456789") for _ in range(15)) + rng.choice("0123456789xX")
            dashes = [rng.choice(DASH_CHARS + " ") for _ in range(3)]
            return f"{digits[0:4]}{dashes[0]}{digits[4:8]}{dashes[1]}{digits[8:12]}{dashes[2]}{digits[12:16]}"

        def junk() -> str:
            return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 4)))

        for _ in range(20000):
            second = orcid_like() if rng.random() < 0.3 else ""
            samples.append(f"{junk()}{orcid_like()}{junk()} {second}")
        matches = 0
        for text in samples:
            match = ORCID_PATTERN.search(text.strip())
            expected = None
            if match is not None:
                matches += 1
                compact = "".join(c for c in match.group(0) if c.isascii() and c.isalnum()).upper()
                expected = f"{compact[0:4]}-{compact[4:8]}-{compact[8:12]}-{compact[12:16]}"
            assert normalize_orcid(text) == expected, text
        assert matches > 5000, "the fuzz must exercise real matches, not only misses"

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

    def test_same_prefix_tokens_empty_is_not_positive_evidence(self):
        assert not same_prefix_tokens("", "alice")
        assert not same_prefix_tokens("", "")
        assert first_names_name_compatible("", "alice", set()) is True

    def test_detect_language_maps_the_native_reliable_result(self):
        import s2and.text.normalize as normalize_module

        class _Native:
            @staticmethod
            def detect_language(_text: str | None) -> tuple[bool, str, float]:
                return True, "en", 0.92

        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(normalize_module, "_native", lambda: _Native())
            detection = detect_language("<b>hello world</b>")

        assert detection == (True, True, "en", pytest.approx(0.92))

    def test_detect_language_keeps_unreliable_known_language_with_zero_reliability(self):
        import s2and.text.normalize as normalize_module

        class _Native:
            @staticmethod
            def detect_language(_text: str | None) -> tuple[bool, str, float]:
                return False, "fr", 0.0

        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(normalize_module, "_native", lambda: _Native())
            detection = detect_language("bonjour monde")

        assert detection.is_reliable is False
        assert detection.is_english is False
        assert detection.predicted_language == "fr"
        assert detection.language_reliability == 0.0

    def test_detect_language_with_the_vendored_detector(self):
        detection = detect_language("A detailed study of neural networks and scientific discovery.")
        assert detection.is_reliable is True
        assert detection.is_english is True
        assert detection.predicted_language == "en"
        assert 0.0 < detection.language_reliability <= 1.0
        assert tuple(detect_language("one")) == (False, False, "un", 0.0)
        assert tuple(detect_language(None)) == (False, False, "un", 0.0)
        assert tuple(detect_language("bad" + chr(0) + " control text")) == (False, False, "un", 0.0)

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

    def test_detect_language_keeps_cld2_unreliable_known_result(self):
        # Real CLD2 output (pycld2 at a11efe26 gave the same): known language, not reliable, so
        # the percentage CLD2 reports must not leak into language_reliability.
        assert tuple(detect_language("Biotechnology에서 배우는 교훈")) == (
            False,
            False,
            "ko",
            0.0,
        )

    def test_detect_language_reads_titles_as_plain_text(self):
        # HTML mode would drop the bracketed words and read English, or decode the entities and
        # read French; plain-text mode (pycld2 isPlainText=True at a11efe26) gives these.
        assert tuple(detect_language("<la des les une pour avec dans> deep learning")) == (True, False, "fr", 0.97)
        assert tuple(detect_language("&eacute;tude de la r&eacute;sistance des mat&eacute;riaux composites")) == (
            False,
            False,
            "un",
            0.0,
        )

    def test_detect_language_rejects_noncharacters_like_pycld2(self):
        title = "Deep learning methods for medical image segmentation"
        assert detect_language(title).predicted_language == "en"
        for character in ("﷐", "﷯", "￾", "￿", "\U0001fffe", "\U0010ffff"):
            assert tuple(detect_language(f"{title} {character}")) == (False, False, "un", 0.0)
            assert tuple(detect_language(character)) == (False, False, "un", 0.0)


def test_native_unexpected_error_propagates(monkeypatch):
    import s2and.text.normalize as normalize_module

    class _Native:
        @staticmethod
        def detect_language(_text: str | None) -> tuple[bool, str, float]:
            raise TypeError("bad detector state")

    monkeypatch.setattr(normalize_module, "_native", lambda: _Native())

    with pytest.raises(TypeError, match="bad detector state"):
        detect_language("hello world")


def test_email_prefix_suffix_keeps_lone_surrogates_and_errors():
    # Lone surrogates (from escaped JSON) cannot cross into Rust; the forward keeps them in the parts.
    assert email_prefix_suffix("\ud800@X") == ("\ud800", "x")
    assert email_prefix_suffix("Jo\ud800hn.\udfff@Ex.org") == ("jo\ud800hn.\udfff", "ex.org")
    assert email_prefix_suffix("\ud800 @x.org") == (None, None)
    # A stand-in already present in the email does not collide with the surrogate's stand-in.
    assert email_prefix_suffix("\U000f0000\ud800@x.org") == ("\U000f0000\ud800", "x.org")
    with pytest.raises(AttributeError):
        email_prefix_suffix(None)  # type: ignore[arg-type]


def test_email_parts_keep_string_like_inputs_and_surrogate_order() -> None:
    from collections import UserString

    import pytest

    from s2and.text import email_prefix_suffix

    assert email_prefix_suffix(UserString("Jo.Hn@Ex.ORG.")) == ("jo.hn", "ex.org")
    with pytest.raises(AttributeError):
        email_prefix_suffix(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        email_prefix_suffix(b"a@b")  # type: ignore[arg-type]
    # Surrogates come back in order, even when the email already holds the first stand-in.
    assert email_prefix_suffix("a\ud800b\udfff@x\ud801y") == ("a\ud800b\udfff", "x\ud801y")
    assert email_prefix_suffix(chr(0xF0000) + "\ud800@X") == (chr(0xF0000) + "\ud800", "x")
