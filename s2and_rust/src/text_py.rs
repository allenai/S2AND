//! Python entry points of free-text normalization and title language detection.
//!
//! `s2and.text` forwards to these, so intake writes the same normalized text and stored
//! languages that the featurizer computes when Arrow inputs lack them.

use pyo3::prelude::*;

use crate::features::email_parts;
use crate::language_detection::detect_language_compat;
use crate::orcid::{normalize_orcid_compact_owned, normalize_orcid_owned};
use crate::text_compat::{normalize_text_compat_native, normalize_title_compat_native};

/// Detection on titles at least this long releases the GIL. Normalization does not: it takes
/// about half a microsecond, less than a release and reacquire is worth.
const RELEASE_GIL_MIN_BYTES: usize = 64;

fn run_released<T: Send>(py: Python<'_>, text: &str, work: impl FnOnce(&str) -> T + Send) -> T {
    if text.len() >= RELEASE_GIL_MIN_BYTES {
        py.allow_threads(|| work(text))
    } else {
        work(text)
    }
}

/// Lowercase ASCII letters separated by single spaces (venues, affiliations, author names).
#[pyfunction(name = "normalize_text", signature = (text))]
fn py_normalize_text(text: Option<&str>) -> String {
    normalize_text_compat_native(text.unwrap_or(""))
}

/// Lowercase ASCII letters and digits separated by single spaces (titles).
#[pyfunction(name = "normalize_title", signature = (text))]
fn py_normalize_title(text: Option<&str>) -> String {
    normalize_title_compat_native(text.unwrap_or(""))
}

/// `(is_reliable, predicted_language, language_reliability)` for one raw title.
#[pyfunction(name = "detect_language", signature = (text))]
fn py_detect_language(py: Python<'_>, text: Option<&str>) -> (bool, String, f64) {
    let audit = run_released(py, text.unwrap_or(""), detect_language_compat);
    (
        audit.is_reliable,
        audit.predicted_language,
        audit.language_reliability,
    )
}

/// The first valid ORCID in `text`, hyphenated, or None (`orcid::normalize_orcid_owned`).
#[pyfunction(name = "normalize_orcid", signature = (text))]
fn py_normalize_orcid(text: &str) -> Option<String> {
    normalize_orcid_owned(text)
}

/// The first valid ORCID in `text` as 16 characters without dashes, or None.
#[pyfunction(name = "normalize_orcid_compact", signature = (text))]
fn py_normalize_orcid_compact(text: &str) -> Option<String> {
    normalize_orcid_compact_owned(text)
}

/// Normalized `(local part, domain)` of one email, or None when malformed (`features::email_parts`,
/// the rule pair email features use).
#[pyfunction(name = "email_parts", signature = (email))]
fn py_email_parts(email: &str) -> Option<(String, String)> {
    email_parts(email)
}

/// Python entry point for `features::normalize_paper_year`: a known publication year, or None for
/// missing dates, years at or below zero and the corpus placeholder stamps.
#[pyfunction(name = "normalize_paper_year", signature = (year))]
fn py_normalize_paper_year(year: Option<i64>) -> Option<i64> {
    crate::features::normalize_paper_year(year)
}

pub(crate) fn add_to_module(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_email_parts, module)?)?;
    module.add_function(wrap_pyfunction!(py_normalize_text, module)?)?;
    module.add_function(wrap_pyfunction!(py_normalize_title, module)?)?;
    module.add_function(wrap_pyfunction!(py_detect_language, module)?)?;
    module.add_function(wrap_pyfunction!(py_normalize_orcid, module)?)?;
    module.add_function(wrap_pyfunction!(py_normalize_orcid_compact, module)?)?;
    module.add_function(wrap_pyfunction!(py_normalize_paper_year, module)?)?;
    module.add(
        "PLACEHOLDER_YEARS",
        crate::features::PLACEHOLDER_YEARS.to_vec(),
    )?;
    Ok(())
}
