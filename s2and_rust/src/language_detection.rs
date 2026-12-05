use cld2::{
    detect_language_ext as cld2_detect_language_ext, Format as Cld2Format,
    Reliability as Cld2Reliability,
};
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

/// Python `str.isalpha` counts only general-category Letter (L*) characters,
/// while Rust's `char::is_alphabetic` is the wider derived `Alphabetic`
/// property (L* plus Nl plus `Other_Alphabetic`, e.g. Indic combining vowel
/// signs). Keep this precheck aligned with Python `s2and.text.detect_language`.
pub(crate) fn is_python_alpha(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_alphabetic();
    }
    ch.general_category_group() == GeneralCategoryGroup::Letter
}

/// Characters pycld2 rejected before scoring: these C0/C1 controls and every Unicode
/// noncharacter (U+FDD0..U+FDEF and the last two code points of each plane).
fn is_pycld2_rejected_control(ch: char) -> bool {
    matches!(
        ch,
        '\u{0000}'..='\u{0008}'
            | '\u{000B}'
            | '\u{000E}'..='\u{001F}'
            | '\u{007F}'..='\u{009F}'
            | '\u{FDD0}'..='\u{FDEF}'
    ) || (ch as u32) & 0xFFFE == 0xFFFE
}

fn is_pycld2_rejected_ascii(byte: u8) -> bool {
    matches!(byte, 0..=8 | 11 | 14..=31 | 127)
}

pub(crate) struct LanguageDetectionAudit {
    pub(crate) predicted_language: String,
    /// CLD2's own reliable flag for a known language; false for unknown text.
    pub(crate) is_reliable: bool,
    pub(crate) language_reliability: f64,
}

pub(crate) fn detect_language_compat(text: &str) -> LanguageDetectionAudit {
    // pycld2 rejects these controls and noncharacters while Rust cld2 accepts them.
    // Python catches that binding error and returns "un"/0.0, so reject the
    // same inputs before applying Rust's word and alphabetic gates.
    let rejected = if text.is_ascii() {
        text.bytes().any(is_pycld2_rejected_ascii)
    } else {
        text.chars().any(is_pycld2_rejected_control)
    };
    if rejected {
        return unknown_language_detection();
    }

    if text.split_whitespace().nth(1).is_none() || !text.chars().any(is_python_alpha) {
        return unknown_language_detection();
    }

    let cld2_result = cld2_detect_language_ext(text, Cld2Format::Text, &Default::default());
    let top_score = cld2_result.scores[0];
    let predicted_language = match top_score.language {
        Some(lang) if lang.0 != "un" => lang.0.to_string(),
        _ => return unknown_language_detection(),
    };

    let is_reliable = cld2_result.reliability == Cld2Reliability::Reliable;
    let language_reliability = if is_reliable {
        top_score.percent as f64 / 100.0
    } else {
        0.0
    };
    LanguageDetectionAudit {
        predicted_language,
        is_reliable,
        language_reliability,
    }
}

fn unknown_language_detection() -> LanguageDetectionAudit {
    LanguageDetectionAudit {
        predicted_language: "un".to_string(),
        is_reliable: false,
        language_reliability: 0.0,
    }
}

#[cfg(test)]
mod alpha_gate_tests {
    use super::{detect_language_compat, is_pycld2_rejected_control, is_python_alpha};

    #[test]
    fn ascii_prechecks_match_unicode_prechecks() {
        use super::{is_pycld2_rejected_ascii, GeneralCategoryGroup, UnicodeGeneralCategory};

        for byte in 0..=127 {
            let ch = char::from(byte);
            assert_eq!(
                is_python_alpha(ch),
                ch.general_category_group() == GeneralCategoryGroup::Letter
            );
            assert_eq!(
                is_pycld2_rejected_ascii(byte),
                is_pycld2_rejected_control(ch)
            );
        }
    }

    #[test]
    fn parallel_detection_matches_serial_results() {
        use rayon::prelude::*;
        let texts = [
            "A detailed study of neural networks and scientific discovery.",
            "Une étude détaillée des réseaux neuronaux et de la découverte scientifique.",
            "Eine ausführliche Untersuchung neuronaler Netze und wissenschaftlicher Entdeckungen.",
            "Un estudio detallado de redes neuronales y descubrimientos científicos.",
            "神经网络与科学发现的详细研究。 这是一个研究标题。",
            "Исследование нейронных сетей и научных открытий.",
            "دراسة مفصلة للشبكات العصبية والاكتشافات العلمية.",
            "",
            "123 456",
            "one",
            "bad\0 control",
            "<b>Scientific evidence and neural networks</b>",
        ];
        let expected: Vec<_> = texts
            .iter()
            .map(|text| detect_language_compat(text))
            .collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        pool.install(|| {
            (0..8192).into_par_iter().for_each(|index| {
                let position = index % texts.len();
                let actual = detect_language_compat(texts[position]);
                assert_eq!(
                    actual.predicted_language,
                    expected[position].predicted_language
                );
                assert_eq!(
                    actual.language_reliability,
                    expected[position].language_reliability
                );
            });
        });
    }

    #[test]
    fn letter_categories_are_python_alpha() {
        for ch in ['a', 'Z', '\u{00E9}', '\u{6C49}', '\u{02B0}', '\u{01C5}'] {
            assert!(is_python_alpha(ch), "{ch:?}");
        }
    }

    #[test]
    fn other_alphabetic_and_letter_number_are_not_python_alpha() {
        // U+093F DEVANAGARI VOWEL SIGN I (Mn, Other_Alphabetic) and
        // U+2160 ROMAN NUMERAL ONE (Nl) are `Alphabetic` in Rust but
        // isalpha() == False in Python.
        for ch in ['\u{093F}', '\u{2160}'] {
            assert!(ch.is_alphabetic(), "{ch:?} lost its Alphabetic property");
            assert!(!is_python_alpha(ch), "{ch:?}");
        }
    }

    #[test]
    fn text_of_only_combining_marks_counts_zero_alpha() {
        assert!(!"\u{093F}\u{0941} \u{093F}".chars().any(is_python_alpha));
    }

    #[test]
    fn pycld2_rejected_control_set_is_exact() {
        let observed = (0..=0x009F)
            .filter_map(char::from_u32)
            .filter(|ch| is_pycld2_rejected_control(*ch))
            .collect::<Vec<_>>();
        let expected = (0..=0x0008)
            .chain([0x000B])
            .chain(0x000E..=0x001F)
            .chain(0x007F..=0x009F)
            .filter_map(char::from_u32)
            .collect::<Vec<_>>();

        assert_eq!(observed, expected);
        assert_eq!(observed.len(), 61);
    }

    #[test]
    fn pycld2_accepted_ascii_whitespace_is_not_rejected() {
        for ch in ['\t', '\n', '\u{000C}', '\r'] {
            assert!(!is_pycld2_rejected_control(ch), "{ch:?}");
        }
    }

    #[test]
    fn pycld2_rejected_controls_return_unknown() {
        for ch in ['\u{0000}', '\u{001C}', '\u{007F}', '\u{0080}', '\u{009F}'] {
            let result = detect_language_compat(&format!(
                "This is a detailed English research title {ch} about neural systems and scientific evaluation."
            ));
            assert_eq!(result.predicted_language, "un", "{ch:?}");
            assert_eq!(result.language_reliability, 0.0, "{ch:?}");
        }
    }

    #[test]
    fn markup_title_uses_plain_text_cld2_mode_matching_python() {
        let result = detect_language_compat(
            "<div>This is a detailed English research title about neural systems and scientific evaluation.</div>",
        );
        assert_eq!(result.predicted_language, "en");
        assert_eq!(result.language_reliability, 0.98);
    }
}
