use crate::{HashMap, HashSet};
use std::sync::Arc;

use crate::constraints::same_prefix_tokens;
use crate::features::{compute_name_counts_data, normalize_paper_year, word_ngrams_counter};
use crate::name_counts::{NameCountsData, RawNameCountMaps};
use crate::orcid::normalize_orcid_owned;
use crate::raw_arrow::readers::{
    RawArrowAuthorSignalData, RawArrowFeature, RawArrowNameCountRarityRow, RawArrowPaper,
    RawArrowPaperEvidenceRow, RawArrowSignature, RawArrowSummarySignalData,
};
use crate::raw_arrow_authors::{sorted_intersection_count, PaperAuthorIndex, PaperCoauthorBlocks};
use crate::text_compat::{
    canonicalize_name_parts_compat, normalize_text_compat_native, normalize_title_compat_native,
};
use crate::{
    build_name_counts_data_from_artifact, counter_data_from_hash_count_map, fnv64,
    hash_string_values, prefilter_affiliation_text, py_len, py_len_above_one,
    query_terms_from_values, raw_arrow_year_mean, term_set_from_normalized_text,
    validate_row_signal_year, vector_norm_f32, RetrievalError, RetrievalQueryData,
    RetrievalSummaryData, RETRIEVAL_MEGA_AUTHOR_THRESHOLD,
};
pub(crate) fn build_raw_arrow_feature(
    signature: &RawArrowSignature,
    paper: Option<&RawArrowPaper>,
    coauthor_blocks: Option<&PaperCoauthorBlocks>,
    specter_by_paper_id: Option<&HashMap<String, Arc<arrow::buffer::ScalarBuffer<f32>>>>,
    raw_name_counts: &RawNameCountMaps,
    name_prefixes: &HashSet<String>,
    affiliation_stopwords: &HashSet<String>,
    orcid_enabled: bool,
) -> RawArrowFeature {
    // Signature author-name fields are canonical_v2; paper titles, venues,
    // affiliations, and authors-as-text keep the legacy normalize_text_compat
    // pipeline below.
    let (first, middle, last_normalized) = canonicalize_name_parts_compat(
        &signature.author_first,
        &signature.author_middle,
        &signature.author_last,
        name_prefixes,
    );
    let name_counts =
        build_name_counts_data_from_artifact(raw_name_counts, &first, &last_normalized);
    let middle_initials: HashSet<char> = middle
        .split_whitespace()
        .filter_map(|token| token.chars().next())
        .collect();

    let (paper_author_count, coauthor_terms) = match coauthor_blocks {
        Some(blocks) => (
            blocks.author_count(),
            blocks.coauthor_terms(signature.position),
        ),
        None => (0, Vec::new()),
    };

    let mut normalized_affiliations = Vec::with_capacity(signature.affiliations.len());
    for affiliation in signature.affiliations.iter() {
        let normalized = normalize_text_compat_native(affiliation);
        if !normalized.is_empty() {
            normalized_affiliations.push(normalized);
        }
    }
    let affiliation_text =
        prefilter_affiliation_text(&normalized_affiliations, affiliation_stopwords);
    let affiliation_terms: HashSet<String> =
        word_ngrams_counter(&affiliation_text).into_keys().collect();

    let (venue_terms, title_terms, year) = if let Some(paper_data) = paper {
        let venue_text = [paper_data.venue.as_str(), paper_data.journal_name.as_str()]
            .iter()
            .filter(|part| !part.trim().is_empty())
            .copied()
            .collect::<Vec<_>>()
            .join(" ");
        let normalized_venue = normalize_text_compat_native(&venue_text);
        let normalized_title = normalize_title_compat_native(&paper_data.title);
        (
            term_set_from_normalized_text(&normalized_venue),
            term_set_from_normalized_text(&normalized_title),
            normalize_paper_year(paper_data.year),
        )
    } else {
        (HashSet::default(), HashSet::default(), None)
    };

    let coauthor_hashes = coauthor_terms.iter().map(|term| term.hash).collect();
    let affiliation_query_terms = query_terms_from_values(&affiliation_terms);
    let affiliation_hashes = affiliation_query_terms
        .iter()
        .map(|term| term.hash)
        .collect();
    let venue_hashes = hash_string_values(&venue_terms);
    let title_hashes = hash_string_values(&title_terms);
    let middle_initial_hashes = {
        let mut hashes: Vec<u64> = middle_initials
            .iter()
            .map(|ch| {
                let mut buf = [0u8; 4];
                fnv64(ch.encode_utf8(&mut buf).as_bytes())
            })
            .collect();
        hashes.sort_unstable();
        hashes.dedup();
        hashes
    };
    // ORCID enablement has two distinct control scopes:
    //   1. Per-request: `orcid_enabled` here, derived from `not clusterer.suppress_orcid`
    //      in [s2and/incremental_linking/production.py] and threaded through the planner.
    //   2. Per-ingest: `use_orcid_id=false` strips ORCIDs while JSON `ANDData`
    //      signatures or Arrow-backed Rust featurizer records are constructed,
    //      as used by offline benchmark/training data prep.
    // When `orcid_enabled=false`, the kernel suppresses ORCID at hash time so the
    // signature.orcid value is irrelevant. When `orcid_enabled=true`, the kernel honors
    // whatever the ingest layer produced â€” a None signature.orcid is "no ORCID for this
    // signature", not an error.
    let orcid_hash = if orcid_enabled {
        signature
            .orcid
            .as_ref()
            .and_then(|value| normalize_orcid_owned(value).map(|orcid| fnv64(orcid.as_bytes())))
    } else {
        None
    };
    let specter = specter_by_paper_id
        .and_then(|values| values.get(&signature.paper_id))
        .map(Arc::clone);
    let specter_norm = specter.as_ref().map(|values| vector_norm_f32(values));
    let canonical_suffix = normalize_text_compat_native(&signature.author_suffix);
    let query_author = [
        first.as_str(),
        middle.as_str(),
        last_normalized.as_str(),
        canonical_suffix.as_str(),
    ]
    .iter()
    .filter(|value| !value.trim().is_empty())
    .copied()
    .collect::<Vec<_>>()
    .join(" ");

    RawArrowFeature {
        query: RetrievalQueryData {
            has_full_first: py_len(&first) > 1,
            first,
            middle_initial_hashes,
            coauthor_hashes,
            coauthor_terms,
            affiliation_hashes,
            affiliation_terms: affiliation_query_terms,
            venue_hashes,
            title_hashes,
            year,
            orcid_hash,
            specter,
            specter_norm,
        },
        name_counts,
        paper_author_count,
        query_author,
    }
}

pub(crate) fn mask_raw_arrow_query(
    base: &RetrievalQueryData,
    requested_view: &str,
) -> Result<(RetrievalQueryData, String), String> {
    let resolved_view = if requested_view == "auto" {
        if base.has_full_first {
            "full"
        } else {
            "initial_only"
        }
    } else if requested_view == "full" || requested_view == "initial_only" {
        requested_view
    } else {
        return Err(format!("Unknown query view: {requested_view}"));
    };
    if resolved_view == "full" {
        return Ok((base.clone(), resolved_view.to_string()));
    }

    let masked = RetrievalQueryData {
        first: base
            .first
            .chars()
            .next()
            .map(|ch| ch.to_string())
            .unwrap_or_default(),
        has_full_first: false,
        middle_initial_hashes: Vec::new(),
        coauthor_hashes: base.coauthor_hashes.clone(),
        coauthor_terms: base.coauthor_terms.clone(),
        affiliation_hashes: base.affiliation_hashes.clone(),
        affiliation_terms: base.affiliation_terms.clone(),
        venue_hashes: base.venue_hashes.clone(),
        title_hashes: base.title_hashes.clone(),
        year: base.year,
        orcid_hash: base.orcid_hash,
        specter: base.specter.clone(),
        specter_norm: base.specter_norm,
    };
    Ok((masked, resolved_view.to_string()))
}

pub(crate) fn euclidean_distance_f32(left: &[f32], right: &[f32]) -> f64 {
    left.iter()
        .zip(right.iter())
        .map(|(left_value, right_value)| {
            let diff = (*left_value as f64) - (*right_value as f64);
            diff * diff
        })
        .sum::<f64>()
        .sqrt()
}

pub(crate) fn validate_raw_arrow_specter_dimensions(
    component_key: &str,
    vectors: &[&[f32]],
) -> Result<(), RetrievalError> {
    let Some(first) = vectors.first() else {
        return Ok(());
    };
    let expected_dim = first.len();
    for vector in vectors.iter().skip(1) {
        if vector.len() != expected_dim {
            return Err(RetrievalError::InvalidValue(format!(
                "component_key '{}' has mixed SPECTER dimensions: expected {}, got {}",
                component_key,
                expected_dim,
                vector.len()
            )));
        }
    }
    Ok(())
}

pub(crate) fn select_raw_arrow_exemplars(
    vectors: &[&[f32]],
    max_exemplars: usize,
) -> Vec<Vec<f32>> {
    if max_exemplars == 0 || vectors.is_empty() {
        return Vec::new();
    }
    if vectors.len() <= max_exemplars {
        return vectors.iter().map(|vector| vector.to_vec()).collect();
    }
    let dim = vectors[0].len();
    let mut centroid = vec![0.0f32; dim];
    for vector in vectors.iter() {
        for (idx, value) in vector.iter().enumerate() {
            centroid[idx] += *value;
        }
    }
    for value in centroid.iter_mut() {
        *value /= vectors.len() as f32;
    }

    let mut selected = Vec::<usize>::new();
    let mut best_index = 0usize;
    let mut best_distance = f64::NEG_INFINITY;
    for (idx, vector) in vectors.iter().enumerate() {
        let distance = euclidean_distance_f32(vector, &centroid);
        if distance > best_distance {
            best_distance = distance;
            best_index = idx;
        }
    }
    selected.push(best_index);
    let mut selected_flags = vec![false; vectors.len()];
    selected_flags[best_index] = true;
    let mut min_distances = vec![f64::INFINITY; vectors.len()];
    for (idx, vector) in vectors.iter().enumerate() {
        if idx != best_index {
            min_distances[idx] = euclidean_distance_f32(vector, vectors[best_index]);
        }
    }

    while selected.len() < max_exemplars {
        let mut next_index = None;
        let mut next_distance = f64::NEG_INFINITY;
        for (idx, distance) in min_distances.iter().enumerate() {
            if selected_flags[idx] {
                continue;
            }
            if *distance > next_distance {
                next_distance = *distance;
                next_index = Some(idx);
            }
        }
        let Some(idx) = next_index else {
            break;
        };
        selected.push(idx);
        selected_flags[idx] = true;
        for (candidate_idx, vector) in vectors.iter().enumerate() {
            if selected_flags[candidate_idx] {
                continue;
            }
            let distance = euclidean_distance_f32(vector, vectors[idx]);
            if distance < min_distances[candidate_idx] {
                min_distances[candidate_idx] = distance;
            }
        }
    }
    selected
        .into_iter()
        .map(|idx| vectors[idx].to_vec())
        .collect()
}

pub(crate) fn build_raw_arrow_summary<S: AsRef<str>>(
    component_key: &str,
    signature_ids: &[S],
    features_by_signature_id: &HashMap<String, Box<RawArrowFeature>>,
    max_exemplars: usize,
) -> Result<RetrievalSummaryData, RetrievalError> {
    let mut first_name_counts: HashMap<String, usize> = HashMap::default();
    let mut middle_initial_counts: HashMap<u64, usize> = HashMap::default();
    let mut coauthor_counts: HashMap<u64, usize> = HashMap::default();
    let mut non_mega_coauthor_counts: HashMap<u64, usize> = HashMap::default();
    let mut affiliation_counts: HashMap<u64, usize> = HashMap::default();
    let mut venue_counts: HashMap<u64, usize> = HashMap::default();
    let mut title_counts: HashMap<u64, usize> = HashMap::default();
    let mut years = Vec::<i64>::new();
    let mut orcid_hashes = Vec::<u64>::new();
    let mut specter_vectors = Vec::<&[f32]>::new();
    let mut max_paper_author_count = 0usize;

    for signature_id in signature_ids {
        let signature_id = signature_id.as_ref();
        let feature = features_by_signature_id.get(signature_id).ok_or_else(|| {
            RetrievalError::MissingKey(format!(
                "cluster seed signature_id '{}' is missing from computed raw Arrow features",
                signature_id
            ))
        })?;
        if py_len(&feature.query.first) > 1 {
            *first_name_counts
                .entry(feature.query.first.clone())
                .or_insert(0) += 1;
        }
        for hash in feature.query.middle_initial_hashes.iter() {
            *middle_initial_counts.entry(*hash).or_insert(0) += 1;
        }
        for hash in feature.query.coauthor_hashes.iter() {
            *coauthor_counts.entry(*hash).or_insert(0) += 1;
            if feature.paper_author_count < RETRIEVAL_MEGA_AUTHOR_THRESHOLD {
                *non_mega_coauthor_counts.entry(*hash).or_insert(0) += 1;
            }
        }
        for hash in feature.query.affiliation_hashes.iter() {
            *affiliation_counts.entry(*hash).or_insert(0) += 1;
        }
        for hash in feature.query.venue_hashes.iter() {
            *venue_counts.entry(*hash).or_insert(0) += 1;
        }
        for hash in feature.query.title_hashes.iter() {
            *title_counts.entry(*hash).or_insert(0) += 1;
        }
        if let Some(year) = feature.query.year {
            years.push(year);
        }
        if let Some(orcid_hash) = feature.query.orcid_hash {
            orcid_hashes.push(orcid_hash);
        }
        // An all-zero or non-finite vector is missing, as in the pairwise SPECTER feature;
        // it must not take an exemplar slot or poison the centroid.
        if let Some(specter) = feature.query.specter.as_ref() {
            let norm = vector_norm_f32(&specter[..]);
            if norm > 0.0 && norm.is_finite() {
                specter_vectors.push(&specter[..]);
            }
        }
        max_paper_author_count = max_paper_author_count.max(feature.paper_author_count);
    }
    validate_raw_arrow_specter_dimensions(component_key, &specter_vectors)?;

    let mut first_name_pairs: Vec<(String, u64)> = first_name_counts
        .into_iter()
        .map(|(name, count)| (name, count as u64))
        .collect();
    first_name_pairs.sort_unstable_by(|left, right| left.0.cmp(&right.0));
    for year in years.iter() {
        validate_row_signal_year(*year, "raw Arrow summary year")?;
    }
    years.sort_unstable();
    orcid_hashes.sort_unstable();
    orcid_hashes.dedup();
    let year_min = years.first().copied();
    let year_max = years.last().copied();
    let year_mean = raw_arrow_year_mean(&years);

    let specter_centroid = if specter_vectors.is_empty() {
        None
    } else {
        let dim = specter_vectors[0].len();
        let mut centroid = vec![0.0f32; dim];
        for vector in specter_vectors.iter() {
            for (idx, value) in vector.iter().enumerate() {
                centroid[idx] += *value;
            }
        }
        for value in centroid.iter_mut() {
            *value /= specter_vectors.len() as f32;
        }
        Some(centroid)
    };
    let specter_centroid_norm = specter_centroid
        .as_ref()
        .map(|values| vector_norm_f32(values));
    let exemplar_vectors = select_raw_arrow_exemplars(&specter_vectors, max_exemplars);
    let exemplar_norms = exemplar_vectors
        .iter()
        .map(|values| vector_norm_f32(values))
        .collect();

    Ok(RetrievalSummaryData {
        component_key: component_key.to_string(),
        size: signature_ids.len(),
        first_name_counts: first_name_pairs,
        middle_initial_counts: counter_data_from_hash_count_map(middle_initial_counts),
        coauthor_counts: counter_data_from_hash_count_map(coauthor_counts),
        non_mega_coauthor_counts: counter_data_from_hash_count_map(non_mega_coauthor_counts),
        affiliation_counts: counter_data_from_hash_count_map(affiliation_counts),
        venue_counts: counter_data_from_hash_count_map(venue_counts),
        title_counts: counter_data_from_hash_count_map(title_counts),
        max_paper_author_count,
        year_min,
        year_max,
        year_mean,
        orcid_hashes,
        specter_centroid,
        specter_centroid_norm,
        exemplar_vectors,
        exemplar_norms,
    })
}

/// Summary signals of a component's members; their papers must be in `author_index`.
pub(crate) fn build_raw_arrow_summary_signals<S: AsRef<str>>(
    signature_ids: &[S],
    features_by_signature_id: &HashMap<String, Box<RawArrowFeature>>,
    signatures: &HashMap<String, RawArrowSignature>,
    author_index: &PaperAuthorIndex,
) -> Result<RawArrowSummarySignalData, String> {
    let mut name_counts_values = Vec::<NameCountsData>::new();
    let mut member_paper_author_names = Vec::<Arc<[u32]>>::with_capacity(signature_ids.len());
    let mut member_paper_author_counts = Vec::<usize>::with_capacity(signature_ids.len());
    let mut member_local10_author_names = Vec::<Vec<u32>>::with_capacity(signature_ids.len());
    let mut member_signature_ids = Vec::<String>::with_capacity(signature_ids.len());

    for signature_id in signature_ids {
        let signature_id = signature_id.as_ref();
        let feature = features_by_signature_id.get(signature_id).ok_or_else(|| {
            format!(
                "cluster seed signature_id '{}' is missing from computed raw Arrow features",
                signature_id
            )
        })?;
        if let Some(name_counts) = feature.name_counts.as_ref() {
            name_counts_values.push(name_counts.clone());
        }
        let signature = signatures.get(signature_id).ok_or_else(|| {
            format!(
                "cluster seed signature_id '{}' is missing from signatures",
                signature_id
            )
        })?;
        let author_signals = author_index.author_signals(signature)?;
        member_paper_author_names.push(author_signals.paper_author_names);
        member_paper_author_counts.push(feature.paper_author_count);
        member_local10_author_names.push(author_signals.local10_author_names);
        member_signature_ids.push(signature_id.to_string());
    }

    Ok(RawArrowSummarySignalData {
        name_counts_values,
        member_paper_author_names,
        member_paper_author_counts,
        member_local10_author_names,
        member_signature_ids,
    })
}

pub(crate) fn round_six(value: f64) -> f32 {
    ((value * 1_000_000.0).round_ties_even() / 1_000_000.0) as f32
}

pub(crate) fn valid_positive_finite(value: f64) -> Option<f64> {
    if value.is_finite() && value > 0.0 {
        Some(value)
    } else {
        None
    }
}

pub(crate) fn update_minimum(target: &mut Option<f64>, value: f64) {
    let Some(valid_value) = valid_positive_finite(value) else {
        return;
    };
    *target = Some(match target {
        Some(current) => current.min(valid_value),
        None => valid_value,
    });
}

/// A paper author count, or NaN when the paper's author list was not recorded.
///
/// Every paper has at least its own author, so a zero count means missing data.
pub(crate) fn recorded_author_count(count: usize) -> f32 {
    if count == 0 {
        f32::NAN
    } else {
        count as f32
    }
}

/// Rarity of the smallest observed name count, or NaN when no count was observed.
///
/// LightGBM handles NaN natively, so a missing count stays missing.
pub(crate) fn name_count_rarity(value: Option<f64>) -> f32 {
    match value {
        Some(count) if count.is_finite() && count > 0.0 => round_six(1.0 / count.sqrt()),
        _ => f32::NAN,
    }
}

pub(crate) fn raw_arrow_name_count_rarity_row(
    query: &RetrievalQueryData,
    query_name_counts: &Option<NameCountsData>,
    summary: &RetrievalSummaryData,
    summary_signals: &RawArrowSummarySignalData,
) -> RawArrowNameCountRarityRow {
    let mut candidate_first_last_min = None;
    let mut candidate_last_min = None;
    for candidate_counts in summary_signals.name_counts_values.iter() {
        update_minimum(&mut candidate_first_last_min, candidate_counts.first_last);
        update_minimum(&mut candidate_last_min, candidate_counts.last);
    }
    let candidate_last_name_count_min_rarity = name_count_rarity(candidate_last_min);
    let candidate_last_first_name_count_min_rarity = name_count_rarity(candidate_first_last_min);

    // A query without name counts, or without a full first name, has no rarity.
    let mut last_name_count_min_rarity = f32::NAN;
    let mut last_first_name_count_min_rarity = f32::NAN;
    if let Some(query_counts) = query_name_counts.as_ref() {
        let mut observed_minima: [Option<f64>; 6] = [None, None, None, None, None, None];
        for candidate_counts in summary_signals.name_counts_values.iter() {
            let values = compute_name_counts_data(Some(query_counts), Some(candidate_counts));
            for (index, value) in values.iter().enumerate() {
                update_minimum(&mut observed_minima[index], *value);
            }
        }
        last_name_count_min_rarity = name_count_rarity(observed_minima[2]);
        if query.has_full_first {
            last_first_name_count_min_rarity = name_count_rarity(observed_minima[1]);
        }
    }

    let mut first_prefix_match = 0.0f64;
    if py_len_above_one(&query.first) && summary.size > 0 {
        for (candidate_first, count) in summary.first_name_counts.iter() {
            if py_len_above_one(candidate_first)
                && same_prefix_tokens(&query.first, candidate_first)
            {
                first_prefix_match =
                    first_prefix_match.max((*count as f64) / (summary.size as f64));
            }
        }
    }

    RawArrowNameCountRarityRow {
        last_name_count_min_rarity,
        candidate_last_name_count_min_rarity,
        candidate_last_first_name_count_min_rarity,
        last_first_name_count_min_rarity,
        // A known zero prefix match fixes the product even without a rarity.
        first_prefix_x_last_first_name_count_min_rarity: if first_prefix_match == 0.0 {
            0.0
        } else {
            round_six(first_prefix_match * (last_first_name_count_min_rarity as f64))
        },
    }
}

pub(crate) fn raw_arrow_paper_evidence_row(
    query_signature_id: &str,
    query_paper_author_count: usize,
    query_author_signals: &RawArrowAuthorSignalData,
    summary_signals: &RawArrowSummarySignalData,
) -> RawArrowPaperEvidenceRow {
    // Each maximum stays None until a comparison has data on both sides, then
    // becomes NaN, so LightGBM sees a missing comparison as missing.
    let mut best_author_jaccard: Option<f64> = None;
    let mut best_author_containment: Option<f64> = None;
    let mut best_author_overlap: Option<f64> = None;
    let mut best_local10_jaccard: Option<f64> = None;
    let mut best_local10_overlap_count: Option<f64> = None;
    let mut best_author_count_log_absdiff: Option<f64> = None;
    let max_into = |best: &mut Option<f64>, value: f64| {
        *best = Some(best.map_or(value, |current| current.max(value)));
    };
    // Every paper has at least its own author, so an empty list was not recorded.
    let query_recorded = !query_author_signals.paper_author_names.is_empty();

    for (((candidate_names, candidate_count), candidate_local10_names), candidate_signature_id) in
        summary_signals
            .member_paper_author_names
            .iter()
            .zip(summary_signals.member_paper_author_counts.iter())
            .zip(summary_signals.member_local10_author_names.iter())
            .zip(summary_signals.member_signature_ids.iter())
    {
        if query_paper_author_count > 0 && *candidate_count > 0 {
            let count_delta = ((query_paper_author_count as f64).ln_1p()
                - (*candidate_count as f64).ln_1p())
            .abs();
            best_author_count_log_absdiff = Some(match best_author_count_log_absdiff {
                Some(current) => current.min(count_delta),
                None => count_delta,
            });
        }
        // Compare only author lists recorded on both sides.
        if !query_recorded || candidate_names.is_empty() {
            continue;
        }
        let intersection =
            sorted_intersection_count(&query_author_signals.paper_author_names, candidate_names);
        let union =
            query_author_signals.paper_author_names.len() + candidate_names.len() - intersection;
        max_into(
            &mut best_author_jaccard,
            (intersection as f64) / (union as f64),
        );
        max_into(&mut best_author_overlap, intersection as f64);
        let denominator = query_author_signals
            .paper_author_names
            .len()
            .min(candidate_names.len());
        max_into(
            &mut best_author_containment,
            (intersection as f64) / (denominator as f64),
        );

        // Match the Python reference: the query's own member row remains valid
        // evidence for full paper-author-list features, but not for the local10
        // window whose focal author must be excluded.
        if query_signature_id == candidate_signature_id {
            continue;
        }

        let local10_intersection = sorted_intersection_count(
            &query_author_signals.local10_author_names,
            candidate_local10_names,
        );
        let local10_union = query_author_signals.local10_author_names.len()
            + candidate_local10_names.len()
            - local10_intersection;
        // Both lists are recorded, so the window overlap is known even when it is empty.
        max_into(&mut best_local10_overlap_count, local10_intersection as f64);
        if local10_union > 0 {
            max_into(
                &mut best_local10_jaccard,
                (local10_intersection as f64) / (local10_union as f64),
            );
        }
    }
    let finish = |best: Option<f64>| best.map_or(f32::NAN, round_six);

    RawArrowPaperEvidenceRow {
        paper_author_list_max_jaccard: finish(best_author_jaccard),
        paper_author_list_max_containment: finish(best_author_containment),
        paper_author_list_max_overlap_count: finish(best_author_overlap),
        local_author_window10_jaccard_max: finish(best_local10_jaccard),
        local_author_window10_overlap_count_max: finish(best_local10_overlap_count),
        best_author_count_log_absdiff: finish(best_author_count_log_absdiff),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::name_counts::RawNameCountMaps;
    use crate::raw_arrow_authors::paper_coauthor_blocks;

    #[test]
    fn round_six_uses_ties_to_even() {
        assert_eq!(round_six(0.0078125), 0.007812_f32);
        assert_eq!(round_six(-0.0078125), -0.007812_f32);
        assert_eq!(round_six(0.0078136), 0.007814_f32);
    }

    #[test]
    fn self_member_contributes_full_author_evidence_but_not_local_window() {
        // Name ids: alice = 0, bob = 1.
        let query = RawArrowAuthorSignalData {
            paper_author_names: Arc::from([0, 1]),
            local10_author_names: vec![1],
        };
        let summary = RawArrowSummarySignalData {
            name_counts_values: Vec::new(),
            member_paper_author_names: vec![Arc::from([0, 1])],
            member_paper_author_counts: vec![2],
            member_local10_author_names: vec![vec![1]],
            member_signature_ids: vec!["query".to_string()],
        };

        let row = raw_arrow_paper_evidence_row("query", 2, &query, &summary);

        assert_eq!(row.paper_author_list_max_jaccard, 1.0);
        assert_eq!(row.paper_author_list_max_containment, 1.0);
        assert_eq!(row.paper_author_list_max_overlap_count, 2.0);
        // Only the query's own row exists, so the local window has no comparison.
        assert!(row.local_author_window10_jaccard_max.is_nan());
        assert!(row.local_author_window10_overlap_count_max.is_nan());
        assert_eq!(row.best_author_count_log_absdiff, 0.0);
    }

    #[test]
    fn missing_author_and_name_count_evidence_is_nan() {
        let query = RawArrowAuthorSignalData {
            paper_author_names: Arc::from([0, 1]),
            local10_author_names: vec![1],
        };
        let empty = RawArrowSummarySignalData {
            name_counts_values: Vec::new(),
            member_paper_author_names: Vec::new(),
            member_paper_author_counts: Vec::new(),
            member_local10_author_names: Vec::new(),
            member_signature_ids: Vec::new(),
        };

        let row = raw_arrow_paper_evidence_row("query", 2, &query, &empty);

        assert!(row.paper_author_list_max_jaccard.is_nan());
        assert!(row.paper_author_list_max_containment.is_nan());
        assert!(row.paper_author_list_max_overlap_count.is_nan());
        assert!(row.local_author_window10_jaccard_max.is_nan());
        assert!(row.local_author_window10_overlap_count_max.is_nan());
        assert!(row.best_author_count_log_absdiff.is_nan());
        // A query paper without recorded authors compares as missing, not as zero overlap.
        let unrecorded = RawArrowAuthorSignalData {
            paper_author_names: Arc::from([]),
            local10_author_names: Vec::new(),
        };
        let member = RawArrowSummarySignalData {
            name_counts_values: Vec::new(),
            member_paper_author_names: vec![Arc::from([0, 1])],
            member_paper_author_counts: vec![2],
            member_local10_author_names: vec![vec![1]],
            member_signature_ids: vec!["member".to_string()],
        };
        let row = raw_arrow_paper_evidence_row("query", 0, &unrecorded, &member);
        assert!(row.paper_author_list_max_jaccard.is_nan());
        assert!(row.paper_author_list_max_overlap_count.is_nan());
        assert!(row.local_author_window10_overlap_count_max.is_nan());
        assert!(row.best_author_count_log_absdiff.is_nan());
        assert!(recorded_author_count(0).is_nan());
        assert_eq!(recorded_author_count(3), 3.0);

        // Two recorded solo papers share no window author: a known zero, with an undefined Jaccard.
        let solo_query = RawArrowAuthorSignalData {
            paper_author_names: Arc::from([0]),
            local10_author_names: Vec::new(),
        };
        let solo_member = RawArrowSummarySignalData {
            name_counts_values: Vec::new(),
            member_paper_author_names: vec![Arc::from([2])],
            member_paper_author_counts: vec![1],
            member_local10_author_names: vec![Vec::new()],
            member_signature_ids: vec!["member".to_string()],
        };
        let row = raw_arrow_paper_evidence_row("query", 1, &solo_query, &solo_member);
        assert_eq!(row.paper_author_list_max_overlap_count, 0.0);
        assert_eq!(row.local_author_window10_overlap_count_max, 0.0);
        assert!(row.local_author_window10_jaccard_max.is_nan());
        assert!(name_count_rarity(None).is_nan());
        assert!(name_count_rarity(Some(0.0)).is_nan());
        assert_eq!(name_count_rarity(Some(4.0)), 0.5);
    }

    #[test]
    fn raw_feature_uses_canonical_query_author_and_digit_preserving_title() {
        let signature = RawArrowSignature {
            paper_id: "p1".to_string(),
            author_first: "...".to_string(),
            author_middle: "B-2".to_string(),
            author_last: "Smith".to_string(),
            author_suffix: "PhD".to_string(),
            author_block: None,
            affiliations: Vec::new(),
            email: None,
            orcid: None,
            position: Some(0),
        };
        let paper = RawArrowPaper {
            title: "Part 1: Co3O4".to_string(),
            has_abstract: false,
            venue: String::new(),
            journal_name: String::new(),
            year: None,
            predicted_language: None,
            is_reliable: None,
            language_reliability: None,
        };

        let feature = build_raw_arrow_feature(
            &signature,
            Some(&paper),
            None,
            None,
            &RawNameCountMaps::default(),
            &HashSet::default(),
            &HashSet::default(),
            false,
        );

        assert_eq!(feature.query_author, "b smith phd");
        assert!(feature.query.title_hashes.contains(&fnv64(b"1")));
        assert!(feature.query.title_hashes.contains(&fnv64(b"co3o4")));
    }

    #[test]
    fn raw_feature_counts_blank_author_rows_without_name_evidence() {
        let signature = RawArrowSignature {
            paper_id: "p1".to_string(),
            author_first: "Alice".to_string(),
            author_middle: String::new(),
            author_last: "Smith".to_string(),
            author_suffix: String::new(),
            author_block: None,
            affiliations: Vec::new(),
            email: None,
            orcid: None,
            position: Some(0),
        };
        let paper_authors = HashMap::from_iter([(
            "p1".to_string(),
            vec![
                (0, "Alice Smith".to_string()),
                (1, String::new()),
                (2, "   ".to_string()),
                (3, "Bob Jones".to_string()),
            ],
        )]);
        let coauthor_blocks = paper_coauthor_blocks([&signature], &paper_authors).expect("blocks");
        let mut author_index = PaperAuthorIndex::default();
        author_index.extend(["p1"], &paper_authors).expect("index");

        let feature = build_raw_arrow_feature(
            &signature,
            None,
            coauthor_blocks.get("p1"),
            None,
            &RawNameCountMaps::default(),
            &HashSet::default(),
            &HashSet::default(),
            false,
        );
        let author_signals = author_index.author_signals(&signature).expect("indexed");

        assert_eq!(feature.paper_author_count, 4);
        assert_eq!(feature.query.coauthor_hashes, vec![fnv64(b"b jones")]);
        let alice = author_index.name_id("alice smith").expect("interned");
        let bob = author_index.name_id("bob jones").expect("interned");
        let mut expected_names = [alice, bob];
        expected_names.sort_unstable();
        assert_eq!(&author_signals.paper_author_names[..], &expected_names[..]);
        assert_eq!(author_signals.local10_author_names, vec![bob]);
    }

    #[test]
    fn raw_feature_treats_none_zero_and_negative_years_as_missing() {
        for year in [None, Some(0), Some(-1)] {
            let signature = RawArrowSignature {
                paper_id: "p1".to_string(),
                author_first: "Alice".to_string(),
                author_middle: String::new(),
                author_last: "Smith".to_string(),
                author_suffix: String::new(),
                author_block: None,
                affiliations: Vec::new(),
                email: None,
                orcid: None,
                position: Some(0),
            };
            let paper = RawArrowPaper {
                title: String::new(),
                has_abstract: false,
                venue: String::new(),
                journal_name: String::new(),
                year,
                predicted_language: None,
                is_reliable: None,
                language_reliability: None,
            };
            let feature = build_raw_arrow_feature(
                &signature,
                Some(&paper),
                None,
                None,
                &RawNameCountMaps::default(),
                &HashSet::default(),
                &HashSet::default(),
                false,
            );

            assert_eq!(feature.query.year, None, "raw year={year:?}");
            let features = HashMap::from_iter([("s1".to_string(), Box::new(feature))]);
            let summary = build_raw_arrow_summary("cluster", &["s1".to_string()], &features, 1)
                .expect("missing years must produce a valid retrieval summary");
            assert_eq!(summary.year_min, None, "raw year={year:?}");
            assert_eq!(summary.year_max, None, "raw year={year:?}");
            assert_eq!(summary.year_mean, None, "raw year={year:?}");
        }
    }

    #[test]
    fn summary_skips_unusable_specter_vectors() {
        let vectors: [&[f32]; 4] = [&[1.0, 0.0], &[0.0, 0.0], &[f32::NAN, 1.0], &[0.0, 1.0]];
        let mut features = HashMap::default();
        let mut ids = Vec::new();
        for (index, values) in vectors.iter().enumerate() {
            let signature = RawArrowSignature {
                paper_id: format!("p{index}"),
                author_first: "Ann".to_string(),
                author_middle: String::new(),
                author_last: "Smith".to_string(),
                author_suffix: String::new(),
                author_block: None,
                affiliations: Vec::new(),
                email: None,
                orcid: None,
                position: Some(0),
            };
            let mut feature = build_raw_arrow_feature(
                &signature,
                None,
                None,
                None,
                &RawNameCountMaps::default(),
                &HashSet::default(),
                &HashSet::default(),
                false,
            );
            feature.query.specter = Some(Arc::new(values.to_vec().into()));
            let id = format!("s{index}");
            features.insert(id.clone(), Box::new(feature));
            ids.push(id);
        }

        let summary = build_raw_arrow_summary("cluster", &ids, &features, 4).expect("summary");

        // The all-zero and non-finite vectors are missing: they take no exemplar slot.
        assert_eq!(summary.exemplar_vectors.len(), 2);
        let centroid = summary.specter_centroid.expect("centroid");
        assert!(centroid.iter().all(|value| value.is_finite()));
    }
}
