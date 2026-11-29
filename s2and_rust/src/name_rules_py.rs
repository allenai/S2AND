//! Python entry points of the name rules.
//!
//! `s2and.text` forwards to these functions, so the name rules have one implementation.
//! Each wraps the crate logic that hard constraints, features and subblocking use.

use pyo3::prelude::*;
use std::sync::Arc;

use crate::constraints::{
    constraint_middle_tokens, constraint_names_conflict, lasts_equivalent_for_constraint,
    middle_names_conflict, reading_forms_of_tokens, spell_middle_tokens, surname_family,
    surname_variant_map, ConstraintNameKey,
};
use crate::ingest_dataset::extract_name_tuples_map;
use crate::text_compat::{
    cjk_given_name_for_constraint, given_name_for_constraint, is_cjk_given_name,
    is_python_whitespace_compat, joined_initials_for_constraint, last_name_allows_joined_initials,
    spelled_middle_initials_for_constraint,
};
use crate::{HashMap, HashSet};

/// Split like Python `str.split()`, which also splits on U+001C..U+001F.
fn py_split(text: &str) -> Vec<&str> {
    text.split(is_python_whitespace_compat)
        .filter(|token| !token.is_empty())
        .collect()
}

/// Python `same_prefix_tokens`: aligned tokens are prefixes of each other; empty is false.
fn py_same_prefix_tokens(a: &str, b: &str) -> bool {
    let (tokens_a, tokens_b) = (py_split(a), py_split(b));
    !tokens_a.is_empty()
        && !tokens_b.is_empty()
        && tokens_a
            .iter()
            .zip(&tokens_b)
            .all(|(x, y)| x.starts_with(y) || y.starts_with(x))
}

/// The middle tokens with a joined-capitals middle split back into initials.
fn spelled_middle_tokens<'a>(middle: &'a str, value: Option<&'a str>) -> Vec<&'a str> {
    let mut tokens = py_split(middle);
    spell_middle_tokens(&mut tokens, value);
    tokens
}

/// The readings a name spells exactly. Only middle tokens are spelled, as in Python.
fn reading_forms(first: &str, middle: &str, other_value: Option<&str>) -> Vec<String> {
    let mut tokens = py_split(first);
    tokens.extend(spelled_middle_tokens(middle, other_value));
    reading_forms_of_tokens(&tokens)
}

#[pyfunction(name = "given_name_for_constraint", signature = (first_raw, middle_raw))]
fn py_given_name_for_constraint(
    first_raw: Option<&str>,
    middle_raw: Option<&str>,
) -> Option<String> {
    given_name_for_constraint(first_raw.unwrap_or(""), middle_raw.unwrap_or(""), None)
}

#[pyfunction(name = "cjk_given_name_for_constraint", signature = (first_raw, middle_raw))]
fn py_cjk_given_name_for_constraint(
    first_raw: Option<&str>,
    middle_raw: Option<&str>,
) -> Option<String> {
    cjk_given_name_for_constraint(first_raw.unwrap_or(""), middle_raw.unwrap_or(""), None)
}

#[pyfunction(name = "is_cjk_given_name", signature = (first_raw, middle_raw))]
fn py_is_cjk_given_name(first_raw: Option<&str>, middle_raw: Option<&str>) -> bool {
    is_cjk_given_name(first_raw.unwrap_or(""), middle_raw.unwrap_or(""), None)
}

#[pyfunction(name = "joined_initials_for_constraint", signature = (first_raw, middle_raw))]
fn py_joined_initials_for_constraint(
    first_raw: Option<&str>,
    middle_raw: Option<&str>,
) -> Option<String> {
    joined_initials_for_constraint(first_raw.unwrap_or(""), middle_raw.unwrap_or(""))
}

#[pyfunction(name = "spelled_middle_initials_for_constraint", signature = (first_raw, middle_raw))]
fn py_spelled_middle_initials_for_constraint(
    first_raw: Option<&str>,
    middle_raw: Option<&str>,
) -> Option<String> {
    spelled_middle_initials_for_constraint(first_raw.unwrap_or(""), middle_raw.unwrap_or(""), None)
}

#[pyfunction(name = "last_name_allows_joined_initials", signature = (last_raw))]
fn py_last_name_allows_joined_initials(last_raw: Option<&str>) -> bool {
    last_name_allows_joined_initials(last_raw.unwrap_or(""), None)
}

#[pyfunction(name = "canonical_lasts_equivalent")]
fn py_canonical_lasts_equivalent(last_a: &str, last_b: &str) -> bool {
    lasts_equivalent_for_constraint(last_a, last_b)
}

#[pyfunction(name = "canonical_surname_family")]
fn py_canonical_surname_family(last: &str) -> String {
    surname_family(last).into_owned()
}

#[pyfunction(name = "surname_variant_map")]
fn py_surname_variant_map() -> HashMap<String, String> {
    surname_variant_map()
        .iter()
        .map(|(variant, canonical)| (variant.to_string(), canonical.to_string()))
        .collect()
}

#[pyfunction(name = "same_prefix_tokens")]
fn py_same_prefix_tokens_export(a: &str, b: &str) -> bool {
    py_same_prefix_tokens(a, b)
}

/// The middle field with a joined-capitals middle split into initials; unchanged otherwise.
#[pyfunction(name = "spell_middle", signature = (middle, value))]
fn py_spell_middle(middle: &str, value: Option<&str>) -> String {
    let before = py_split(middle).len();
    let tokens = spelled_middle_tokens(middle, value);
    if tokens.len() == before {
        middle.to_string()
    } else {
        tokens.join(" ")
    }
}

#[pyfunction(name = "spelled_reading_forms", signature = (first, middle, other_value = None))]
fn py_spelled_reading_forms(first: &str, middle: &str, other_value: Option<&str>) -> Vec<String> {
    reading_forms(first, middle, other_value)
}

#[pyfunction(name = "joined_initials_match", signature = (reading, first, middle, other_value = None))]
fn py_joined_initials_match(
    reading: &str,
    first: &str,
    middle: &str,
    other_value: Option<&str>,
) -> bool {
    reading_forms(first, middle, other_value)
        .iter()
        .any(|form| form == reading)
}

#[pyfunction(name = "constraint_middle_tokens")]
fn py_constraint_middle_tokens(
    first_a: &str,
    middle_a: &str,
    first_b: &str,
    middle_b: &str,
) -> (Vec<String>, Vec<String>) {
    let (tokens_a, tokens_b) = constraint_middle_tokens(first_a, middle_a, first_b, middle_b);
    (
        tokens_a.into_iter().map(str::to_string).collect(),
        tokens_b.into_iter().map(str::to_string).collect(),
    )
}

#[pyfunction(name = "middle_names_conflict")]
fn py_middle_names_conflict(middle_a: Vec<String>, middle_b: Vec<String>) -> bool {
    let tokens_a: Vec<&str> = middle_a.iter().map(String::as_str).collect();
    let tokens_b: Vec<&str> = middle_b.iter().map(String::as_str).collect();
    middle_names_conflict(&tokens_a, &tokens_b)
}

/// The hard name rule with one set of first-name aliases.
///
/// Build it once where the aliases are resolved and pass it down; building one from a
/// large alias set per comparison is slow.
#[pyclass(name = "NameRules", module = "s2and._s2and_rust", frozen)]
pub(crate) struct NameRules {
    pub(crate) aliases: Arc<HashMap<String, HashSet<String>>>,
}

impl NameRules {
    fn aliased(&self, first_a: &str, first_b: &str) -> bool {
        self.aliases
            .get(first_a)
            .is_some_and(|others| others.contains(first_b))
    }
}

#[pymethods]
impl NameRules {
    /// Aliases are stored in both directions, verbatim (case-sensitive).
    #[new]
    fn new(name_tuples: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            aliases: Arc::new(extract_name_tuples_map(name_tuples)?),
        })
    }

    /// Whether two canonical first names are compatible: one is missing, they match by
    /// aligned prefixes, or they are aliases.
    fn first_names_compatible(&self, first_a: &str, first_b: &str) -> bool {
        py_split(first_a).is_empty()
            || py_split(first_b).is_empty()
            || py_same_prefix_tokens(first_a, first_b)
            || self.aliased(first_a, first_b)
    }

    /// Whether two canonical names violate the hard name rule. `given_*` are
    /// `given_name_for_constraint` values, or None to leave the CJK and joined-initials
    /// readings out.
    #[pyo3(signature = (first_a, middle_a, last_a, given_a, first_b, middle_b, last_b, given_b))]
    #[allow(clippy::too_many_arguments)]
    fn names_conflict(
        &self,
        first_a: &str,
        middle_a: &str,
        last_a: &str,
        given_a: Option<&str>,
        first_b: &str,
        middle_b: &str,
        last_b: &str,
        given_b: Option<&str>,
    ) -> bool {
        let key_a = ConstraintNameKey::new(first_a, middle_a, last_a, given_a);
        let key_b = ConstraintNameKey::new(first_b, middle_b, last_b, given_b);
        constraint_names_conflict(&key_a, &key_b, || self.aliased(first_a, first_b))
    }

    fn __len__(&self) -> usize {
        self.aliases.values().map(HashSet::len).sum::<usize>()
    }
}

pub(crate) fn add_to_module(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NameRules>()?;
    module.add_function(wrap_pyfunction!(py_given_name_for_constraint, module)?)?;
    module.add_function(wrap_pyfunction!(py_cjk_given_name_for_constraint, module)?)?;
    module.add_function(wrap_pyfunction!(py_is_cjk_given_name, module)?)?;
    module.add_function(wrap_pyfunction!(py_joined_initials_for_constraint, module)?)?;
    module.add_function(wrap_pyfunction!(
        py_spelled_middle_initials_for_constraint,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        py_last_name_allows_joined_initials,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(py_canonical_lasts_equivalent, module)?)?;
    module.add_function(wrap_pyfunction!(py_canonical_surname_family, module)?)?;
    module.add_function(wrap_pyfunction!(py_surname_variant_map, module)?)?;
    module.add_function(wrap_pyfunction!(py_same_prefix_tokens_export, module)?)?;
    module.add_function(wrap_pyfunction!(py_spell_middle, module)?)?;
    module.add_function(wrap_pyfunction!(py_spelled_reading_forms, module)?)?;
    module.add_function(wrap_pyfunction!(py_joined_initials_match, module)?)?;
    module.add_function(wrap_pyfunction!(py_constraint_middle_tokens, module)?)?;
    module.add_function(wrap_pyfunction!(py_middle_names_conflict, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packaged_surname_variants_are_valid() {
        let pairs =
            crate::constraints::parse_surname_variants(crate::constraints::SURNAME_VARIANTS)
                .expect("valid packaged table");
        assert!(!pairs.is_empty());
    }

    #[test]
    fn surname_variant_checks_reject_bad_tables() {
        use crate::constraints::parse_surname_variants as parse;
        assert!(parse("b,a\na,b").is_err(), "unsorted");
        assert!(parse("a,b,c").is_err(), "malformed");
        assert!(parse("ab,ab").is_err(), "self-mapped");
        assert!(parse("ab,cd\nab,ef").is_err(), "repeated");
        assert!(parse("ab,cd\ncd,ef").is_err(), "chained");
        assert!(parse("ab,cd\nef,cd").is_ok());
    }

    #[test]
    fn reading_forms_spell_only_middle_tokens() {
        // ("Dr IP", None, "Wells") canonicalizes to first "ip", middle "": nothing to spell.
        assert_eq!(reading_forms("ip", "", Some("Sip")), vec!["Ji".to_string()]);
        assert_eq!(
            reading_forms("johanna", "ip", Some("Sip")),
            vec!["Jjip".to_string()]
        );
    }

    #[test]
    fn python_whitespace_splits_include_separator_controls() {
        assert!(!py_same_prefix_tokens("jo\u{1c}ann", "jo beth"));
        assert!(py_same_prefix_tokens("jo ann", "jo an"));
        assert!(!py_same_prefix_tokens("", "jo"));
    }
}
