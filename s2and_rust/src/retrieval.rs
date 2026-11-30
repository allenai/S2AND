use super::*;
use crate::retrieval_overlap::{
    component_overlap, overlap_scores, ComponentOverlap, OverlapIndex, PreparedQuery,
};

mod bounded;
use bounded::SpecterBall;
pub(crate) use bounded::{PendingPlanQuery, PlanFirstPass};
#[derive(Clone)]
pub(crate) struct RetrievalSummaryData {
    pub(crate) component_key: String,
    pub(crate) size: usize,
    pub(crate) first_name_counts: Vec<(String, u64)>,
    pub(crate) middle_initial_counts: Option<CounterData>,
    pub(crate) coauthor_counts: Option<CounterData>,
    pub(crate) non_mega_coauthor_counts: Option<CounterData>,
    pub(crate) affiliation_counts: Option<CounterData>,
    pub(crate) venue_counts: Option<CounterData>,
    pub(crate) title_counts: Option<CounterData>,
    pub(crate) max_paper_author_count: usize,
    pub(crate) year_min: Option<i64>,
    pub(crate) year_max: Option<i64>,
    pub(crate) year_mean: Option<f64>,
    pub(crate) orcid_hashes: Vec<u64>,
    pub(crate) specter_centroid: Option<Vec<f32>>,
    pub(crate) specter_centroid_norm: Option<f64>,
    pub(crate) exemplar_vectors: Vec<Vec<f32>>,
    pub(crate) exemplar_norms: Vec<f64>,
}

#[derive(Clone, Copy)]
pub(crate) struct RetrievalQueryTerm {
    pub(crate) hash: u64,
    pub(crate) token_count: u8,
}

#[derive(Clone)]
pub(crate) struct RetrievalQueryData {
    pub(crate) first: String,
    pub(crate) has_full_first: bool,
    pub(crate) middle_initial_hashes: Vec<u64>,
    pub(crate) coauthor_hashes: Vec<u64>,
    pub(crate) coauthor_terms: Vec<RetrievalQueryTerm>,
    pub(crate) affiliation_hashes: Vec<u64>,
    pub(crate) affiliation_terms: Vec<RetrievalQueryTerm>,
    pub(crate) venue_hashes: Vec<u64>,
    pub(crate) title_hashes: Vec<u64>,
    pub(crate) year: Option<i64>,
    pub(crate) orcid_hash: Option<u64>,
    pub(crate) specter: Option<Arc<arrow::buffer::ScalarBuffer<f32>>>,
    pub(crate) specter_norm: Option<f64>,
}

#[derive(Clone, Copy)]
pub(crate) struct RetrievalHybridWeights {
    pub(crate) centroid: f64,
    pub(crate) coauthor: f64,
    pub(crate) affiliation: f64,
    pub(crate) middle: f64,
    pub(crate) first_name: f64,
}

pub(crate) const DEFAULT_HYBRID_CENTROID_POLICY_NAME: &str = "h_wang_any_input_v2";
const DEFAULT_HYBRID_CENTROID_WEIGHTS: RetrievalHybridWeights = RetrievalHybridWeights {
    centroid: 0.527232,
    coauthor: 0.223412,
    affiliation: 0.146909,
    middle: 0.009439,
    first_name: 0.093007,
};
const DEFAULT_INITIAL_ONLY_HYBRID_CENTROID_WEIGHTS: RetrievalHybridWeights =
    RetrievalHybridWeights {
        centroid: 0.520012,
        coauthor: 0.220264,
        affiliation: 0.109278,
        middle: 0.150447,
        first_name: 0.0,
    };
pub(crate) const INCREMENTAL_LINKING_PAIR_PLAN_ROW_SIGNALS: [&str; 1] = ["row_orcid_match"];
pub(crate) const INCREMENTAL_LINKING_PAIR_PLAN_SUPPORTED_KWARGS: [&str; 5] = [
    "num_threads",
    "query_signature_ids",
    "retrieval_subblock_index",
    "query_candidate_component_keys_by_signature_id",
    "full_first_global_backfill_count",
];
pub(crate) const RAW_ARROW_QUERY_SIGNATURE_PLANNER_METHODS: [&str; 6] = [
    "from_query_signatures",
    "from_auto_queries",
    "plan_query_signatures",
    "plan",
    "name_counts_index",
    "build_telemetry",
];
pub(crate) const RETRIEVAL_MIDDLE_INITIAL_CONFLICT_SCORE: f64 = -0.25;
pub(crate) const RETRIEVAL_YEAR_SCORE_DECAY_YEARS: f64 = 15.0;
pub(crate) const RETRIEVAL_YEAR_SCORE_RANGE_GAP: i64 = 10;
pub(crate) const RETRIEVAL_YEAR_SCORE_RANGE_PENALTY: f64 = 0.15;
const RETRIEVAL_HARD_FILTER_MAX_YEAR_GAP: i64 = 35;
pub(crate) const RETRIEVAL_MEGA_AUTHOR_THRESHOLD: usize = 50;

fn candidate_indices_excluding(
    summary_count: usize,
    excluded_candidate_indices: Option<&HashSet<usize>>,
) -> Vec<usize> {
    let indices = (0..summary_count).collect::<Vec<_>>();
    let Some(excluded) = excluded_candidate_indices else {
        return indices;
    };
    if excluded.is_empty() {
        return indices;
    }
    indices
        .into_iter()
        .filter(|index| !excluded.contains(index))
        .collect()
}

#[derive(Clone, Copy)]
pub(crate) enum RetrievalFirstNameMode {
    Prefix,
    ExactThenPrefixHalf,
}

#[derive(Clone, Copy)]
pub(crate) struct RetrievalOverlapConfig {
    pub(crate) use_idf: bool,
    pub(crate) per_term_cap: Option<f64>,
    pub(crate) total_cap: Option<f64>,
    pub(crate) min_token_count: u8,
    pub(crate) unigram_weight: f64,
    pub(crate) multi_token_weight: f64,
}

pub(crate) struct RustHybridCentroidRetriever {
    pub(crate) summaries: Vec<RetrievalSummaryData>,
    pub(crate) component_index_by_key: HashMap<String, usize>,
    pub(crate) coauthor_cluster_df: HashMap<u64, usize>,
    pub(crate) non_mega_coauthor_cluster_df: HashMap<u64, usize>,
    pub(crate) affiliation_cluster_df: HashMap<u64, usize>,
    /// Inverted coauthor and affiliation counters of `summaries`. Retrievers
    /// that only score given rows, such as the labeled-row plan, skip it.
    overlap_index: Option<OverlapIndex>,
    /// Each summary's SPECTER ball for planning bounds; empty with the index.
    specter_balls: Vec<Option<SpecterBall>>,
}

#[derive(Default)]
pub(crate) struct RetrievalPairPlanQueryResult {
    pub(crate) row_query_signature_indices: Vec<u32>,
    pub(crate) row_component_keys: Vec<String>,
    pub(crate) row_retrieval_scores: Vec<f32>,
    pub(crate) row_retrieval_ranks: Vec<u16>,
    pub(crate) row_component_sizes: Vec<u32>,
    pub(crate) row_named_signature_counts: Vec<u32>,
    pub(crate) row_dominant_first_names: Vec<String>,
    pub(crate) row_candidate_year_min: Vec<i32>,
    pub(crate) row_candidate_year_max: Vec<i32>,
    pub(crate) row_candidate_year_range_missing: Vec<u8>,
    pub(crate) row_query_first_tokens: Vec<String>,
    pub(crate) row_query_years: Vec<i32>,
    pub(crate) row_query_year_missing: Vec<u8>,
    pub(crate) row_query_has_affiliations: Vec<u8>,
    pub(crate) row_query_has_coauthors: Vec<u8>,
    pub(crate) row_orcid_match: Vec<u8>,
    pub(crate) row_middle_initial_compatibility: Vec<f32>,
    pub(crate) row_affiliation_overlap: Vec<f32>,
    pub(crate) row_coauthor_overlap: Vec<f32>,
    pub(crate) row_venue_overlap: Vec<f32>,
    pub(crate) row_year_compatibility: Vec<f32>,
    pub(crate) row_title_overlap: Vec<f32>,
    pub(crate) row_specter_centroid_similarity: Vec<f32>,
    pub(crate) row_specter_exemplar_similarity: Vec<f32>,
    pub(crate) right_signature_indices_by_row: Vec<Vec<u32>>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RetrievalError {
    InvalidValue(String),
    MissingKey(String),
    Overflow(String),
}

impl std::fmt::Display for RetrievalError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let message = match self {
            Self::InvalidValue(message) | Self::MissingKey(message) | Self::Overflow(message) => {
                message
            }
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for RetrievalError {}

pub(crate) fn retrieval_error_to_py(error: RetrievalError) -> PyErr {
    match error {
        RetrievalError::InvalidValue(message) => pyo3::exceptions::PyValueError::new_err(message),
        RetrievalError::MissingKey(message) => pyo3::exceptions::PyKeyError::new_err(message),
        RetrievalError::Overflow(message) => pyo3::exceptions::PyOverflowError::new_err(message),
    }
}

pub(crate) fn year_signal_value(
    year: Option<i64>,
    field_name: &str,
) -> Result<(i32, u8), RetrievalError> {
    let Some(value) = year else {
        return Ok((i32::MIN, 1));
    };
    let converted = validate_row_signal_year(value, field_name)?;
    Ok((converted, 0))
}

pub(crate) fn validate_row_signal_year(year: i64, field_name: &str) -> Result<i32, RetrievalError> {
    let converted = i32::try_from(year).map_err(|_| {
        RetrievalError::InvalidValue(format!(
            "{field_name} is outside the supported i32 range: {year}"
        ))
    })?;
    if converted == i32::MIN {
        return Err(RetrievalError::InvalidValue(format!(
            "{field_name} uses reserved missing-year sentinel value: {year}"
        )));
    }
    Ok(converted)
}

pub(crate) fn raw_arrow_year_mean(years: &[i64]) -> Option<f64> {
    if years.is_empty() {
        return None;
    }
    let sum: i128 = years.iter().map(|year| i128::from(*year)).sum();
    Some(sum as f64 / years.len() as f64)
}

pub(crate) fn row_named_signature_count(
    first_name_counts: &[(String, u64)],
) -> Result<u32, RetrievalError> {
    let total = first_name_counts
        .iter()
        .try_fold(0u64, |current, (_first_name, count)| {
            current.checked_add(*count).ok_or_else(|| {
                RetrievalError::Overflow(
                    "named_signature_count exceeds the supported u64 range".to_string(),
                )
            })
        })?;
    Ok(total.min(u32::MAX as u64) as u32)
}

pub(crate) struct RetrievalCandidateSelection {
    pub(crate) indices: Vec<usize>,
    pub(crate) return_all: bool,
}

impl RustHybridCentroidRetriever {
    /// Move the summaries and indexes out, leaving an empty retriever.
    pub(crate) fn take_contents(&mut self) -> Self {
        std::mem::replace(
            self,
            Self {
                summaries: Vec::new(),
                component_index_by_key: HashMap::default(),
                coauthor_cluster_df: HashMap::default(),
                non_mega_coauthor_cluster_df: HashMap::default(),
                affiliation_cluster_df: HashMap::default(),
                overlap_index: None,
                specter_balls: Vec::new(),
            },
        )
    }

    /// Index `summaries`: component keys, per-term cluster document frequencies
    /// and, when the retriever ranks candidates, the inverted overlap counters.
    pub(crate) fn from_summaries(
        summaries: Vec<RetrievalSummaryData>,
        with_overlap_index: bool,
    ) -> Result<Self, RetrievalError> {
        let mut component_index_by_key =
            HashMap::with_capacity_and_hasher(summaries.len(), Default::default());
        component_index_by_key.extend(
            summaries
                .iter()
                .enumerate()
                .map(|(index, summary)| (summary.component_key.clone(), index)),
        );
        let overlap_index = with_overlap_index
            .then(|| OverlapIndex::build(&summaries))
            .transpose()?;
        let specter_balls = if with_overlap_index {
            Self::specter_balls_of(&summaries)
        } else {
            Vec::new()
        };
        // The index's posting counts are the document frequencies, so a ranking
        // retriever reads them off instead of hashing every counter entry again.
        let (coauthor_cluster_df, non_mega_coauthor_cluster_df, affiliation_cluster_df) =
            match overlap_index.as_ref() {
                Some(index) => index.document_frequencies(),
                None => {
                    let mut coauthor_cluster_df = HashMap::default();
                    let mut non_mega_coauthor_cluster_df = HashMap::default();
                    let mut affiliation_cluster_df = HashMap::default();
                    for summary in &summaries {
                        increment_df_from_counter(
                            &summary.coauthor_counts,
                            &mut coauthor_cluster_df,
                        );
                        increment_df_from_counter(
                            &summary.non_mega_coauthor_counts,
                            &mut non_mega_coauthor_cluster_df,
                        );
                        increment_df_from_counter(
                            &summary.affiliation_counts,
                            &mut affiliation_cluster_df,
                        );
                    }
                    (
                        coauthor_cluster_df,
                        non_mega_coauthor_cluster_df,
                        affiliation_cluster_df,
                    )
                }
            };
        Ok(Self {
            summaries,
            component_index_by_key,
            coauthor_cluster_df,
            non_mega_coauthor_cluster_df,
            affiliation_cluster_df,
            overlap_index,
            specter_balls,
        })
    }

    fn overlap_index(&self) -> &OverlapIndex {
        self.overlap_index
            .as_ref()
            .expect("retrievers that rank candidates are built with an overlap index")
    }

    fn prepare_query(&self, query: &RetrievalQueryData) -> PreparedQuery {
        PreparedQuery::new(
            query,
            &self.coauthor_cluster_df,
            &self.non_mega_coauthor_cluster_df,
            &self.affiliation_cluster_df,
            self.summaries.len(),
        )
    }

    /// Hybrid score of candidate `idx`. Indexed components use the query's
    /// posting walk; an override summary is looked up directly.
    fn score_candidate(
        &self,
        query_data: &RetrievalQueryData,
        prepared: &PreparedQuery,
        overlaps: &[ComponentOverlap],
        idx: usize,
        override_index: Option<usize>,
        override_summary: Option<&RetrievalSummaryData>,
        specter_scores: Option<&[f64]>,
    ) -> f32 {
        let summary = self.summary_for_candidate_index(idx, override_index, override_summary);
        let overridden = Some(idx) == override_index && override_summary.is_some();
        let overlap = if overridden {
            component_overlap(query_data, prepared, summary)
        } else {
            overlaps[idx]
        };
        // A precomputed row holds this query's SPECTER score of every summary;
        // an override summary is not in it.
        let specter_score = match specter_scores {
            Some(row) if !overridden => row[idx],
            _ => fused_specter_score(query_data, summary),
        };
        score_candidate_with_overlap(query_data, prepared, summary, &overlap, specter_score)
    }

    /// SPECTER scores of each query against every summary, one row per query.
    ///
    /// Equals `fused_specter_score` for every pair, bit for bit. Summaries are
    /// the outer loop, so each summary's vectors are read from memory once per
    /// block of queries. Queries are converted to f64 once, and each vector
    /// chunk is converted once for a group of up to four queries; the old
    /// per-pair calls repeated both conversions for every summary.
    /// Upper bounds of each query's SPECTER score against every summary.
    ///
    /// The exact score (`specter_score_rows`) is the largest of 0.0 and the
    /// cosines of the summary's vectors, NaN cosines ignored. Here each cosine
    /// comes from an f32 lane dot product plus `f32_dot_relative_error_bound`,
    /// so every bound is at or above the exact score. Summaries with more
    /// vectors than the fused kernel holds get an infinite bound.
    #[cfg(test)]
    pub(crate) fn specter_score_upper_bounds(
        &self,
        queries: &[RetrievalQueryData],
    ) -> Vec<Vec<f32>> {
        let query_count = queries.len();
        if query_count == 0 {
            return Vec::new();
        }
        // Each summary's bounds for the whole block, summaries on the pool: a
        // pass plans few blocks, so threads would otherwise wait on the last ones.
        let mut columns = vec![0.0f32; self.summaries.len() * query_count];
        columns
            .par_chunks_mut(query_count)
            .zip(self.summaries.par_iter())
            .with_min_len(SPECTER_BOUND_SUMMARIES_PER_TASK)
            .for_each(|(column, summary)| specter_bound_column(summary, queries, column));
        let mut rows = vec![vec![0.0f32; self.summaries.len()]; query_count];
        for (index, column) in columns.chunks_exact(query_count).enumerate() {
            for (row, bound) in rows.iter_mut().zip(column) {
                row[index] = *bound;
            }
        }
        rows
    }

    /// Every summary's first names, interned.
    pub(crate) fn first_name_index(&self) -> FirstNameIndex {
        let mut ids: HashMap<&str, u32> = HashMap::default();
        let mut names: Vec<String> = Vec::new();
        let summary_names = self
            .summaries
            .iter()
            .map(|summary| {
                summary
                    .first_name_counts
                    .iter()
                    .filter(|(first_name, _)| py_len_above_one(first_name))
                    .map(|(first_name, count)| {
                        let id = *ids.entry(first_name.as_str()).or_insert_with(|| {
                            names.push(first_name.clone());
                            (names.len() - 1) as u32
                        });
                        (id, (*count as f64) / (summary.size.max(1) as f64))
                    })
                    .collect()
            })
            .collect();
        FirstNameIndex {
            names,
            summary_names,
        }
    }

    /// The middle-initial and first-name part of the hybrid score of every
    /// summary for `query`: weight times score, as `hybrid_centroid_score`
    /// adds them. First names come from `index` (`first_name_index`).
    #[cfg(test)]
    pub(crate) fn name_score_terms_indexed(
        &self,
        query: &RetrievalQueryData,
        index: &FirstNameIndex,
    ) -> Vec<f64> {
        self.name_score_terms_with_middle(query, index, &self.middle_terms(query))
    }

    /// `name_score_terms_indexed`, with middle-initial terms from `cache`.
    pub(crate) fn name_score_terms_cached(
        &self,
        query: &RetrievalQueryData,
        index: &FirstNameIndex,
        cache: &mut MiddleTermCache,
    ) -> Vec<f64> {
        let position = cache
            .entries
            .iter()
            .position(|(has_full_first, hashes, _)| {
                *has_full_first == query.has_full_first && *hashes == query.middle_initial_hashes
            })
            .unwrap_or_else(|| {
                if cache.entries.len() == MIDDLE_TERM_CACHE_ENTRIES {
                    cache.entries.remove(0);
                }
                cache.entries.push((
                    query.has_full_first,
                    query.middle_initial_hashes.clone(),
                    self.middle_terms(query),
                ));
                cache.entries.len() - 1
            });
        self.name_score_terms_with_middle(query, index, &cache.entries[position].2)
    }

    /// Weight times middle-initial score of every summary for `query`.
    fn middle_terms(&self, query: &RetrievalQueryData) -> Vec<f64> {
        let weights = if query.has_full_first {
            DEFAULT_HYBRID_CENTROID_WEIGHTS
        } else {
            DEFAULT_INITIAL_ONLY_HYBRID_CENTROID_WEIGHTS
        };
        self.summaries
            .iter()
            .map(|summary| {
                weights.middle
                    * middle_initial_score_hashes(
                        &query.middle_initial_hashes,
                        &summary.middle_initial_counts,
                        summary.size,
                    )
            })
            .collect()
    }

    /// Name terms from each summary's precomputed middle-initial term.
    fn name_score_terms_with_middle(
        &self,
        query: &RetrievalQueryData,
        index: &FirstNameIndex,
        middle_terms: &[f64],
    ) -> Vec<f64> {
        let weights = if query.has_full_first {
            DEFAULT_HYBRID_CENTROID_WEIGHTS
        } else {
            DEFAULT_INITIAL_ONLY_HYBRID_CENTROID_WEIGHTS
        };
        let mode = if query.has_full_first {
            RetrievalFirstNameMode::ExactThenPrefixHalf
        } else {
            RetrievalFirstNameMode::Prefix
        };
        let factors = if py_len_above_one(&query.first) && weights.first_name != 0.0 {
            Some(index.factors(&query.first, mode))
        } else {
            None
        };
        self.summaries
            .iter()
            .zip(&index.summary_names)
            .zip(middle_terms)
            .map(|((summary, names), middle_term)| {
                let first_name_score = match factors.as_ref() {
                    Some(factors) if summary.size > 0 => names
                        .iter()
                        .map(|(id, share)| share * factors[*id as usize])
                        .fold(0.0f64, f64::max),
                    _ => 0.0,
                };
                middle_term + weights.first_name * first_name_score
            })
            .collect()
    }

    /// `name_score_terms_indexed` without a shared index; tests compare them.
    #[cfg(test)]
    pub(crate) fn name_score_terms(&self, query: &RetrievalQueryData) -> Vec<f64> {
        let weights = if query.has_full_first {
            DEFAULT_HYBRID_CENTROID_WEIGHTS
        } else {
            DEFAULT_INITIAL_ONLY_HYBRID_CENTROID_WEIGHTS
        };
        let mode = if query.has_full_first {
            RetrievalFirstNameMode::ExactThenPrefixHalf
        } else {
            RetrievalFirstNameMode::Prefix
        };
        self.summaries
            .iter()
            .map(|summary| {
                weights.middle
                    * middle_initial_score_hashes(
                        &query.middle_initial_hashes,
                        &summary.middle_initial_counts,
                        summary.size,
                    )
                    + weights.first_name
                        * first_name_score_mode(
                            &query.first,
                            &summary.first_name_counts,
                            summary.size,
                            mode,
                        )
            })
            .collect()
    }

    /// The top `top_k` candidates by exact score, scoring exactly only those
    /// whose upper bound can reach the k-th exact score.
    ///
    /// A candidate's bound adds its exact overlap terms, its name terms and
    /// the weighted SPECTER bound, plus slack for summation order. The first
    /// exact pass scores the candidates with the highest bounds and takes
    /// their k-th f32 score `t`. Any candidate in the final top k has an f32
    /// score at or above `t`, so an exact score above `t` minus one f32 ulp,
    /// so a bound at least that high; every such candidate is scored exactly.
    /// The ranking then matches `score_top_k_candidate_indices_default_inner`.
    #[cfg(test)]
    fn score_top_k_bounded(
        &self,
        query_data: &RetrievalQueryData,
        candidate_indices: &[usize],
        top_k: usize,
        specter_upper_bounds: &[f32],
        name_terms: &[f64],
    ) -> Vec<(usize, f32)> {
        if top_k == 0 || candidate_indices.is_empty() {
            return Vec::new();
        }
        let prepared = self.prepare_query(query_data);
        let overlaps =
            self.overlap_index()
                .component_overlaps(query_data, &prepared, self.summaries.len());
        let weights = if query_data.has_full_first {
            DEFAULT_HYBRID_CENTROID_WEIGHTS
        } else {
            DEFAULT_INITIAL_ONLY_HYBRID_CENTROID_WEIGHTS
        };
        let exact = |idx: usize| {
            (
                idx,
                self.score_candidate(query_data, &prepared, &overlaps, idx, None, None, None),
            )
        };
        if candidate_indices.len() <= top_k {
            let mut scored: Vec<(usize, f32)> =
                candidate_indices.iter().map(|idx| exact(*idx)).collect();
            self.keep_sorted_top_k_scored_candidates(&mut scored, top_k, None, None);
            return scored;
        }
        // Most components share no term with the query. Their overlap scores
        // are exactly zero, so the bound skips reading their summaries.
        let zero_overlaps_score_zero = prepared.zero_numerators_score_zero();
        let mut bounds: Vec<(f64, usize)> = candidate_indices
            .iter()
            .map(|&idx| {
                let overlap = &overlaps[idx];
                let (coauthor, affiliation) =
                    if zero_overlaps_score_zero && overlap.has_zero_numerators() {
                        (0.0, 0.0)
                    } else {
                        overlap_scores(query_data, &prepared, &self.summaries[idx], overlap)
                    };
                let bound = weights.centroid * f64::from(specter_upper_bounds[idx])
                    + weights.coauthor * coauthor
                    + weights.affiliation * affiliation
                    + name_terms[idx];
                // Slack for summing in a different order than the exact score.
                (bound + 1e-9 * (1.0 + bound.abs()), idx)
            })
            .collect();
        let first_pass = (4 * top_k).max(top_k + 16).min(bounds.len());
        bounds.select_nth_unstable_by(first_pass - 1, |left, right| right.0.total_cmp(&left.0));
        let mut scored: Vec<(usize, f32)> = bounds[..first_pass]
            .iter()
            .map(|(_, idx)| exact(*idx))
            .collect();
        let mut kth = scored.clone();
        self.keep_sorted_top_k_scored_candidates(&mut kth, top_k, None, None);
        if let Some(&(_, threshold)) = kth.last().filter(|_| kth.len() == top_k) {
            let spacing = f64::from(threshold.abs().next_up() - threshold.abs());
            let cutoff = f64::from(threshold) - 2.0 * spacing;
            scored.extend(
                bounds[first_pass..]
                    .iter()
                    .filter(|(bound, _)| *bound >= cutoff || bound.is_nan())
                    .map(|(_, idx)| exact(*idx)),
            );
        } else {
            scored.extend(bounds[first_pass..].iter().map(|(_, idx)| exact(*idx)));
        }
        self.keep_sorted_top_k_scored_candidates(&mut scored, top_k, None, None);
        scored
    }

    #[cfg(test)]
    pub(crate) fn specter_score_rows(&self, queries: &[RetrievalQueryData]) -> Vec<Vec<f64>> {
        let mut rows = vec![vec![0.0f64; self.summaries.len()]; queries.len()];
        let prepared: Vec<Option<(Vec<f64>, f64)>> = queries
            .iter()
            .map(|query| match (query.specter.as_ref(), query.specter_norm) {
                (Some(values), Some(norm)) => {
                    Some((values.iter().map(|value| f64::from(*value)).collect(), norm))
                }
                _ => None,
            })
            .collect();
        // Query indices with a vector, by vector length (one length in practice).
        let mut by_length: Vec<(usize, Vec<usize>)> = Vec::new();
        for (query_index, query) in prepared.iter().enumerate() {
            if let Some((values, _)) = query {
                match by_length.iter_mut().find(|(len, _)| *len == values.len()) {
                    Some((_, members)) => members.push(query_index),
                    None => by_length.push((values.len(), vec![query_index])),
                }
            }
        }
        let mut dots = vec![[0.0f64; 5]; queries.len()];
        // A vector is widened once per block of queries, not once per group.
        let mut widened: Vec<f64> = Vec::new();
        for (index, summary) in self.summaries.iter().enumerate() {
            let centroid = match (
                summary.specter_centroid.as_ref(),
                summary.specter_centroid_norm,
            ) {
                (Some(vector), Some(norm)) => Some((&vector[..], norm)),
                _ => None,
            };
            let centroid_slots = usize::from(centroid.is_some());
            if summary.exemplar_vectors.len() + centroid_slots > 5 {
                // More vectors than the fused kernel holds: the reference path.
                for (row, query) in rows.iter_mut().zip(queries) {
                    row[index] = fused_specter_score(query, summary);
                }
                continue;
            }
            // Slot 0 is the centroid when present; the exemplars follow in order.
            let mut vectors: [&[f32]; 5] = [&[]; 5];
            let mut norms = [0.0f64; 5];
            let mut count = 0;
            if let Some((vector, norm)) = centroid {
                vectors[0] = vector;
                norms[0] = norm;
                count = 1;
            }
            let first_exemplar = count;
            for (vector, norm) in summary
                .exemplar_vectors
                .iter()
                .zip(summary.exemplar_norms.iter())
            {
                vectors[count] = &vector[..];
                norms[count] = *norm;
                count += 1;
            }
            // Widen each vector once; then each query takes all its dot products
            // in one pass, so the query streams from cache once per summary.
            widened.clear();
            for vector in &vectors[..count] {
                widened.extend(vector.iter().map(|value| f64::from(*value)));
            }
            let mut slot_starts = [0usize; 5];
            for slot in 1..count {
                slot_starts[slot] = slot_starts[slot - 1] + vectors[slot - 1].len();
            }
            for (length, members) in &by_length {
                // Only equal-length queries take a dot product; others score NaN.
                let mut slots = [0usize; 5];
                let mut slot_count = 0;
                for slot in 0..count {
                    if vectors[slot].len() == *length {
                        slots[slot_count] = slot;
                        slot_count += 1;
                    }
                }
                if slot_count == 0 {
                    continue;
                }
                let slot_values: [&[f64]; 5] = std::array::from_fn(|position| {
                    if position < slot_count {
                        let slot = slots[position];
                        &widened[slot_starts[slot]..slot_starts[slot] + length]
                    } else {
                        &[]
                    }
                });
                for query_index in members {
                    let Some((values, _)) = &prepared[*query_index] else {
                        continue;
                    };
                    let sums = vector_group_dot_products(values, &slot_values[..slot_count]);
                    for position in 0..slot_count {
                        dots[*query_index][slots[position]] = sums[position];
                    }
                }
            }
            for (query_index, query) in prepared.iter().enumerate() {
                let Some((query_values, query_norm)) = query else {
                    rows[query_index][index] = 0.0;
                    continue;
                };
                let len = query_values.len();
                let cosine = |slot: usize| -> f64 {
                    if vectors[slot].len() != len {
                        f64::NAN
                    } else if *query_norm == 0.0 || norms[slot] == 0.0 {
                        0.0
                    } else {
                        dots[query_index][slot] / (query_norm * norms[slot])
                    }
                };
                let centroid_score = if centroid.is_some() { cosine(0) } else { 0.0 };
                let exemplar_score = (first_exemplar..count).map(cosine).fold(0.0f64, f64::max);
                rows[query_index][index] = centroid_score.max(exemplar_score);
            }
        }
        rows
    }

    fn summary_for_candidate_index<'a>(
        &'a self,
        idx: usize,
        override_index: Option<usize>,
        override_summary: Option<&'a RetrievalSummaryData>,
    ) -> &'a RetrievalSummaryData {
        match (override_index, override_summary) {
            (Some(replaced_idx), Some(replaced_summary)) if idx == replaced_idx => replaced_summary,
            _ => &self.summaries[idx],
        }
    }

    fn compare_scored_candidates(
        &self,
        left: &(usize, f32),
        right: &(usize, f32),
        override_index: Option<usize>,
        override_summary: Option<&RetrievalSummaryData>,
    ) -> Ordering {
        let left_component_key = self
            .summary_for_candidate_index(left.0, override_index, override_summary)
            .component_key
            .as_str();
        let right_component_key = self
            .summary_for_candidate_index(right.0, override_index, override_summary)
            .component_key
            .as_str();
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left_component_key.cmp(right_component_key))
    }

    fn keep_sorted_top_k_scored_candidates(
        &self,
        scored: &mut Vec<(usize, f32)>,
        top_k: usize,
        override_index: Option<usize>,
        override_summary: Option<&RetrievalSummaryData>,
    ) {
        if top_k == 0 {
            scored.clear();
            return;
        }
        let limit = top_k.min(scored.len());
        if limit < scored.len() {
            scored.select_nth_unstable_by(limit - 1, |left, right| {
                self.compare_scored_candidates(left, right, override_index, override_summary)
            });
            scored.truncate(limit);
        }
        scored.sort_unstable_by(|left, right| {
            self.compare_scored_candidates(left, right, override_index, override_summary)
        });
    }

    fn score_top_k_candidate_indices_default_inner(
        &self,
        query_data: &RetrievalQueryData,
        candidate_indices: &[usize],
        top_k: usize,
        override_index: Option<usize>,
        override_summary: Option<&RetrievalSummaryData>,
        specter_scores: Option<&[f64]>,
    ) -> Vec<(usize, f32)> {
        let prepared = self.prepare_query(query_data);
        let overlaps =
            self.overlap_index()
                .component_overlaps(query_data, &prepared, self.summaries.len());
        let mut scored = candidate_indices
            .iter()
            .map(|idx| {
                (
                    *idx,
                    self.score_candidate(
                        query_data,
                        &prepared,
                        &overlaps,
                        *idx,
                        override_index,
                        override_summary,
                        specter_scores,
                    ),
                )
            })
            .collect::<Vec<_>>();
        self.keep_sorted_top_k_scored_candidates(
            &mut scored,
            top_k,
            override_index,
            override_summary,
        );
        scored
    }

    fn hard_filtered_candidate_indices_for_query(
        &self,
        query_data: &RetrievalQueryData,
        mut candidate_indices: Vec<usize>,
    ) -> RetrievalCandidateSelection {
        if let Some(selection) =
            self.orcid_candidate_selection_for_query(query_data, candidate_indices.iter().copied())
        {
            return selection;
        }

        // Drop middle-initial conflicts unless that drops every candidate, then
        // impossible years among those kept unless that drops every one. Both
        // tests run in one pass over the summaries, and one more keeps the result.
        let check_middle = !query_data.middle_initial_hashes.is_empty();
        let check_year = query_data.year.is_some();
        if check_middle || check_year {
            const MIDDLE_OK: u8 = 1;
            const YEAR_OK: u8 = 2;
            let flags: Vec<u8> = candidate_indices
                .iter()
                .map(|&idx| {
                    let summary = &self.summaries[idx];
                    let middle_ok = !check_middle
                        || !has_middle_initial_conflict(
                            &query_data.middle_initial_hashes,
                            &summary.middle_initial_counts,
                        );
                    let year_ok = !check_year
                        || !has_impossible_year_conflict(
                            query_data.year,
                            summary,
                            RETRIEVAL_HARD_FILTER_MAX_YEAR_GAP,
                        );
                    (if middle_ok { MIDDLE_OK } else { 0 }) | (if year_ok { YEAR_OK } else { 0 })
                })
                .collect();
            let filter_middle = flags.iter().any(|flag| flag & MIDDLE_OK != 0);
            let kept_by_middle = |flag: u8| !filter_middle || flag & MIDDLE_OK != 0;
            let filter_year = flags
                .iter()
                .any(|&flag| kept_by_middle(flag) && flag & YEAR_OK != 0);
            let mut flags = flags.into_iter();
            candidate_indices.retain(|_| {
                let flag = flags.next().expect("one flag per candidate");
                kept_by_middle(flag) && (!filter_year || flag & YEAR_OK != 0)
            });
        }

        RetrievalCandidateSelection {
            indices: candidate_indices,
            return_all: false,
        }
    }

    fn orcid_candidate_selection_for_query<I>(
        &self,
        query_data: &RetrievalQueryData,
        candidate_indices: I,
    ) -> Option<RetrievalCandidateSelection>
    where
        I: IntoIterator<Item = usize>,
    {
        let orcid_hash = query_data.orcid_hash?;
        let orcid_matches: Vec<usize> = candidate_indices
            .into_iter()
            .filter(|idx| contains_hashed_value(&self.summaries[*idx].orcid_hashes, orcid_hash))
            .collect();
        if orcid_matches.is_empty() {
            None
        } else {
            Some(RetrievalCandidateSelection {
                indices: orcid_matches,
                return_all: true,
            })
        }
    }

    fn candidate_indices_for_pair_plan_query(
        &self,
        query_data: &RetrievalQueryData,
        excluded_candidate_indices: Option<&HashSet<usize>>,
    ) -> RetrievalCandidateSelection {
        // The hard filter checks for an ORCID match first, so no separate scan is needed.
        let candidate_indices =
            candidate_indices_excluding(self.summaries.len(), excluded_candidate_indices);
        self.hard_filtered_candidate_indices_for_query(query_data, candidate_indices)
    }

    /// A plan query's candidates and how many it keeps, or None without candidates.
    pub(crate) fn plan_query_candidates(
        &self,
        current_query: &RetrievalQueryData,
        excluded_candidate_indices: Option<&HashSet<usize>>,
        top_k: usize,
    ) -> Option<(RetrievalCandidateSelection, usize)> {
        let selection =
            self.candidate_indices_for_pair_plan_query(current_query, excluded_candidate_indices);
        if selection.indices.is_empty() {
            return None;
        }
        let effective_top_k = if selection.return_all {
            selection.indices.len()
        } else {
            top_k
        };
        Some((selection, effective_top_k))
    }

    /// Every candidate of `candidate_indices` scored exactly, best `top_k` first.
    pub(crate) fn plan_score_all(
        &self,
        current_query: &RetrievalQueryData,
        candidate_indices: &[usize],
        top_k: usize,
    ) -> Vec<(usize, f32)> {
        self.score_top_k_candidate_indices_default_inner(
            current_query,
            candidate_indices,
            top_k,
            None,
            None,
            None,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_pair_plan_query_result(
        &self,
        current_query: &RetrievalQueryData,
        row_query_first_token: &str,
        query_signature_index: u32,
        excluded_candidate_indices: Option<&HashSet<usize>>,
        component_member_indices: &HashMap<String, Vec<u32>>,
        top_k: usize,
        scoring: PlanScoring<'_>,
    ) -> Result<RetrievalPairPlanQueryResult, RetrievalError> {
        let Some((selection, effective_top_k)) =
            self.plan_query_candidates(current_query, excluded_candidate_indices, top_k)
        else {
            return Ok(RetrievalPairPlanQueryResult::default());
        };
        let scored = match scoring {
            PlanScoring::Bounded {
                specter_upper_bounds,
                name_terms,
            } if !selection.return_all => self.score_top_k_bounded(
                current_query,
                &selection.indices,
                effective_top_k,
                specter_upper_bounds,
                name_terms,
            ),
            PlanScoring::Bounded { .. } => self.score_top_k_candidate_indices_default_inner(
                current_query,
                &selection.indices,
                effective_top_k,
                None,
                None,
                None,
            ),
            PlanScoring::Exact(specter_scores) => self.score_top_k_candidate_indices_default_inner(
                current_query,
                &selection.indices,
                effective_top_k,
                None,
                None,
                specter_scores,
            ),
        };
        self.plan_query_rows(
            current_query,
            row_query_first_token,
            query_signature_index,
            |_, key| component_member_indices.get(key).cloned(),
            &scored,
        )
    }

    /// The plan rows of a query's ranked candidates `scored`.
    pub(crate) fn plan_query_rows(
        &self,
        current_query: &RetrievalQueryData,
        row_query_first_token: &str,
        query_signature_index: u32,
        member_indices_for: impl Fn(usize, &str) -> Option<Vec<u32>>,
        scored: &[(usize, f32)],
    ) -> Result<RetrievalPairPlanQueryResult, RetrievalError> {
        let mut result = RetrievalPairPlanQueryResult::default();
        let (query_year, query_year_missing) = year_signal_value(current_query.year, "query year")?;
        let query_has_affiliations = u8::from(!current_query.affiliation_hashes.is_empty());
        let query_has_coauthors = u8::from(!current_query.coauthor_hashes.is_empty());
        for (rank_offset, (summary_index, score)) in scored.iter().enumerate() {
            let summary = &self.summaries[*summary_index];
            let Some(member_indices) = member_indices_for(*summary_index, &summary.component_key)
            else {
                return Err(RetrievalError::MissingKey(format!(
                    "Missing component members for retrieved component_key: {}",
                    summary.component_key
                )));
            };
            let chooser_features = chooser_summary_features(current_query, summary);
            let mut dominant_first_name = "";
            let mut dominant_first_count = 0u64;
            for (first_name, count) in summary.first_name_counts.iter() {
                if *count > dominant_first_count
                    || (*count == dominant_first_count && first_name.as_str() > dominant_first_name)
                {
                    dominant_first_name = first_name.as_str();
                    dominant_first_count = *count;
                }
            }

            result
                .row_query_signature_indices
                .push(query_signature_index);
            result
                .row_component_keys
                .push(summary.component_key.clone());
            result.row_retrieval_scores.push(*score);
            result
                .row_retrieval_ranks
                .push(retrieval_rank_from_zero_based_offset(
                    rank_offset,
                    "Rust retrieval",
                )?);
            result
                .row_component_sizes
                .push(summary.size.min(u32::MAX as usize) as u32);
            result
                .row_named_signature_counts
                .push(row_named_signature_count(&summary.first_name_counts)?);
            result
                .row_dominant_first_names
                .push(dominant_first_name.to_string());
            let (candidate_year_min, candidate_year_min_missing) =
                year_signal_value(summary.year_min, "candidate year_min")?;
            let (candidate_year_max, candidate_year_max_missing) =
                year_signal_value(summary.year_max, "candidate year_max")?;
            result.row_candidate_year_min.push(candidate_year_min);
            result.row_candidate_year_max.push(candidate_year_max);
            result.row_candidate_year_range_missing.push(u8::from(
                candidate_year_min_missing != 0 || candidate_year_max_missing != 0,
            ));
            result
                .row_query_first_tokens
                .push(row_query_first_token.to_string());
            result.row_query_years.push(query_year);
            result.row_query_year_missing.push(query_year_missing);
            result
                .row_query_has_affiliations
                .push(query_has_affiliations);
            result.row_query_has_coauthors.push(query_has_coauthors);
            result
                .row_orcid_match
                .push(u8::from(current_query.orcid_hash.is_some_and(
                    |orcid_hash| contains_hashed_value(&summary.orcid_hashes, orcid_hash),
                )));
            result
                .row_middle_initial_compatibility
                .push(chooser_features[0]);
            result.row_affiliation_overlap.push(chooser_features[1]);
            result.row_coauthor_overlap.push(chooser_features[2]);
            result.row_venue_overlap.push(chooser_features[3]);
            result.row_year_compatibility.push(chooser_features[4]);
            result.row_title_overlap.push(chooser_features[5]);
            result
                .row_specter_centroid_similarity
                .push(chooser_features[6]);
            result
                .row_specter_exemplar_similarity
                .push(chooser_features[7]);
            result.right_signature_indices_by_row.push(member_indices);
        }
        Ok(result)
    }
}

fn score_candidate_with_overlap(
    query: &RetrievalQueryData,
    prepared: &PreparedQuery,
    summary: &RetrievalSummaryData,
    overlap: &ComponentOverlap,
    specter_score: f64,
) -> f32 {
    let (coauthor, affiliation) = overlap_scores(query, prepared, summary, overlap);
    hybrid_centroid_score(query, summary, coauthor, affiliation, specter_score)
}

/// Summaries per pool task when bounding a block of queries.
#[cfg(test)]
const SPECTER_BOUND_SUMMARIES_PER_TASK: usize = 64;

/// `column[row]` is an upper bound of query `row`'s SPECTER score against `summary`.
///
/// The exact score is the largest of 0.0 and the cosines of the summary's
/// vectors, NaN cosines ignored. Each cosine here comes from an f32 lane dot
/// product plus `f32_dot_relative_error_bound`, so every bound is at or above
/// the exact score. Summaries with more vectors than the fused kernel holds
/// get an infinite bound. Queries without a vector keep the 0.0 in `column`.
#[cfg(test)]
fn specter_bound_column(
    summary: &RetrievalSummaryData,
    queries: &[RetrievalQueryData],
    column: &mut [f32],
) {
    let centroid = match (
        summary.specter_centroid.as_ref(),
        summary.specter_centroid_norm,
    ) {
        (Some(vector), Some(norm)) => Some((&vector[..], norm)),
        _ => None,
    };
    if summary.exemplar_vectors.len() + usize::from(centroid.is_some()) > 5 {
        column.fill(f32::INFINITY);
        return;
    }
    let mut vectors: [&[f32]; 5] = [&[]; 5];
    let mut norms = [0.0f64; 5];
    let mut count = 0;
    if let Some((vector, norm)) = centroid {
        vectors[0] = vector;
        norms[0] = norm;
        count = 1;
    }
    for (vector, norm) in summary
        .exemplar_vectors
        .iter()
        .zip(summary.exemplar_norms.iter())
    {
        vectors[count] = &vector[..];
        norms[count] = *norm;
        count += 1;
    }
    // Queries with a vector of the summary vectors' common length go two
    // at a time; any other query takes its own pass.
    let common_length = (count > 0 && vectors[..count].iter().all(|v| v.len() == vectors[0].len()))
        .then(|| vectors[0].len());
    let bound_of = |dots: &[f32; 5], slots: &[usize], query_norm: f64, len: usize| -> f32 {
        let error = f32_dot_relative_error_bound(len);
        let mut bound = 0.0f64;
        for (position, slot) in slots.iter().enumerate() {
            let norm = norms[*slot];
            let cosine = f32_cosine_upper_bound(dots[position], query_norm, norm, error);
            bound = bound.max(cosine);
        }
        f32_at_or_above(bound)
    };
    let all_slots = [0usize, 1, 2, 3, 4];
    let mut pending: Option<(usize, &[f32], f64)> = None;
    for (row_index, query) in queries.iter().enumerate() {
        let (Some(values), Some(query_norm)) = (query.specter.as_ref(), query.specter_norm) else {
            // The exact score is 0.0 without a query vector.
            continue;
        };
        let values: &[f32] = values;
        if common_length == Some(values.len()) {
            match pending.take() {
                Some((first_row, first_values, first_norm)) => {
                    let (first_dots, second_dots) =
                        f32_lane_dots_pair(first_values, values, &vectors[..count]);
                    column[first_row] =
                        bound_of(&first_dots, &all_slots[..count], first_norm, values.len());
                    column[row_index] =
                        bound_of(&second_dots, &all_slots[..count], query_norm, values.len());
                }
                None => pending = Some((row_index, values, query_norm)),
            }
            continue;
        }
        let len = values.len();
        let mut same_length: [&[f32]; 5] = [&[]; 5];
        let mut slots = [0usize; 5];
        let mut matched = 0;
        for slot in 0..count {
            if vectors[slot].len() == len {
                same_length[matched] = vectors[slot];
                slots[matched] = slot;
                matched += 1;
            }
        }
        let dots = f32_lane_dots(values, &same_length[..matched]);
        column[row_index] = bound_of(&dots, &slots[..matched], query_norm, len);
    }
    if let Some((row_index, values, query_norm)) = pending {
        let dots = f32_lane_dots(values, &vectors[..count]);
        column[row_index] = bound_of(&dots, &all_slots[..count], query_norm, values.len());
    }
}

pub(crate) fn exact_name_match_compat(a: &str, b: &str) -> bool {
    !a.is_empty() && a == b
}

/// Mean share of the component that carries each query value, or NaN when either side has no values.
///
/// Only the chooser row signals use it; they reach LightGBM, which handles NaN natively.
pub(crate) fn counter_query_overlap_hashes(
    query_hashes: &[u64],
    counter: &Option<CounterData>,
    size: usize,
) -> f64 {
    let Some(counter_data) = counter.as_ref() else {
        return f64::NAN;
    };
    if size == 0 || query_hashes.is_empty() || counter_data.is_empty() {
        return f64::NAN;
    }
    let mut overlap = 0.0f64;
    for query_hash in query_hashes {
        if let Ok(index) = counter_data.keys.binary_search(query_hash) {
            overlap += (counter_data.values[index] as f64) / (size as f64);
        }
    }
    overlap / (query_hashes.len() as f64)
}

pub(crate) fn overlap_idf_weight(
    df_map: &HashMap<u64, usize>,
    hash: u64,
    total_summary_count: usize,
) -> f64 {
    let df = df_map.get(&hash).copied().unwrap_or(0) as f64;
    (((total_summary_count as f64) + 1.0) / (df + 1.0)).ln() + 1.0
}

pub(crate) fn overlap_query_term_weight(
    term: &RetrievalQueryTerm,
    df_map: &HashMap<u64, usize>,
    total_summary_count: usize,
    config: RetrievalOverlapConfig,
) -> f64 {
    if term.token_count < config.min_token_count {
        return 0.0;
    }
    let mut weight = if term.token_count <= 1 {
        config.unigram_weight
    } else {
        config.multi_token_weight
    };
    if config.use_idf {
        weight *= overlap_idf_weight(df_map, term.hash, total_summary_count);
    }
    weight.max(0.0)
}

pub(crate) fn middle_initial_score_hashes(
    query_hashes: &[u64],
    counter: &Option<CounterData>,
    size: usize,
) -> f64 {
    let Some(counter_data) = counter.as_ref() else {
        return 0.0;
    };
    if size == 0 || query_hashes.is_empty() || counter_data.is_empty() {
        return 0.0;
    }
    let mut overlap = 0.0f64;
    let mut overlap_found = false;
    for query_hash in query_hashes {
        if let Ok(index) = counter_data.keys.binary_search(query_hash) {
            overlap += (counter_data.values[index] as f64) / (size as f64);
            overlap_found = true;
        }
    }
    if overlap_found {
        overlap / (query_hashes.len() as f64)
    } else {
        RETRIEVAL_MIDDLE_INITIAL_CONFLICT_SCORE
    }
}

pub(crate) fn first_name_score_mode(
    query_first: &str,
    counts: &[(String, u64)],
    size: usize,
    mode: RetrievalFirstNameMode,
) -> f64 {
    if size == 0 || !py_len_above_one(query_first) || counts.is_empty() {
        return 0.0;
    }
    let mut best = 0.0f64;
    for (first_name, count) in counts.iter() {
        if !py_len_above_one(first_name) {
            continue;
        }
        let share = (*count as f64) / (size as f64);
        let candidate = match mode {
            RetrievalFirstNameMode::Prefix => {
                if same_prefix_tokens(query_first, first_name) {
                    share
                } else {
                    0.0
                }
            }
            RetrievalFirstNameMode::ExactThenPrefixHalf => {
                if exact_name_match_compat(query_first, first_name) {
                    share
                } else if same_prefix_tokens(query_first, first_name) {
                    share * 0.5
                } else {
                    0.0
                }
            }
        };
        best = best.max(candidate);
    }
    best
}

/// Year compatibility of the query with a component, or NaN when either year is missing.
pub(crate) fn year_score(query_year: Option<i64>, summary: &RetrievalSummaryData) -> f64 {
    let Some(query_year_value) = query_year else {
        return f64::NAN;
    };
    let Some(year_mean) = summary.year_mean else {
        return f64::NAN;
    };
    let distance = ((query_year_value as f64) - year_mean).abs();
    let mut score = (1.0 - (distance / RETRIEVAL_YEAR_SCORE_DECAY_YEARS)).max(0.0);
    if let (Some(year_min), Some(year_max)) = (summary.year_min, summary.year_max) {
        if query_year_value < year_min.saturating_sub(RETRIEVAL_YEAR_SCORE_RANGE_GAP)
            || query_year_value > year_max.saturating_add(RETRIEVAL_YEAR_SCORE_RANGE_GAP)
        {
            score -= RETRIEVAL_YEAR_SCORE_RANGE_PENALTY;
        }
    }
    score
}

pub(crate) fn contains_hashed_value(sorted_hashes: &[u64], target: u64) -> bool {
    sorted_hashes.binary_search(&target).is_ok()
}

pub(crate) fn has_middle_initial_conflict(
    query_hashes: &[u64],
    counter: &Option<CounterData>,
) -> bool {
    let Some(counter_data) = counter.as_ref() else {
        return false;
    };
    if query_hashes.is_empty() || counter_data.is_empty() {
        return false;
    }
    !query_hashes
        .iter()
        .any(|query_hash| counter_data.keys.binary_search(query_hash).is_ok())
}

pub(crate) fn has_impossible_year_conflict(
    query_year: Option<i64>,
    summary: &RetrievalSummaryData,
    max_year_gap: i64,
) -> bool {
    let Some(query_year_value) = query_year else {
        return false;
    };
    let (Some(year_min), Some(year_max)) = (summary.year_min, summary.year_max) else {
        return false;
    };
    query_year_value < year_min.saturating_sub(max_year_gap)
        || query_year_value > year_max.saturating_add(max_year_gap)
}

pub(crate) const COAUTHOR_OVERLAP_CONFIG: RetrievalOverlapConfig = RetrievalOverlapConfig {
    use_idf: true,
    per_term_cap: Some(0.35),
    total_cap: None,
    min_token_count: 1,
    unigram_weight: 1.0,
    multi_token_weight: 1.0,
};

pub(crate) const AFFILIATION_OVERLAP_CONFIG: RetrievalOverlapConfig = RetrievalOverlapConfig {
    use_idf: true,
    per_term_cap: None,
    total_cap: None,
    min_token_count: 1,
    unigram_weight: 1.0,
    multi_token_weight: 1.0,
};

/// The summaries' first names, interned, for computing first-name terms of
/// many summaries with one string comparison per distinct name.
pub(crate) struct FirstNameIndex {
    names: Vec<String>,
    /// Per summary: `(name id, share of the summary)` for names longer than
    /// one character, as `first_name_score_mode` counts them.
    summary_names: Vec<Vec<(u32, f64)>>,
}

impl FirstNameIndex {
    /// Per name id, the factor `first_name_score_mode` applies to its share
    /// for `query_first` in `mode`: 1.0, 0.5 or 0.0.
    fn factors(&self, query_first: &str, mode: RetrievalFirstNameMode) -> Vec<f64> {
        self.names
            .iter()
            .map(|first_name| match mode {
                RetrievalFirstNameMode::Prefix => {
                    if same_prefix_tokens(query_first, first_name) {
                        1.0
                    } else {
                        0.0
                    }
                }
                RetrievalFirstNameMode::ExactThenPrefixHalf => {
                    if exact_name_match_compat(query_first, first_name) {
                        1.0
                    } else if same_prefix_tokens(query_first, first_name) {
                        0.5
                    } else {
                        0.0
                    }
                }
            })
            .collect()
    }
}

/// Middle-initial terms most recently computed for one block of queries.
/// Queries sorted by name key change first names often and middle initials
/// rarely, so a few entries serve most of a block.
#[derive(Default)]
pub(crate) struct MiddleTermCache {
    entries: Vec<(bool, Vec<u64>, Vec<f64>)>,
}

/// Entries a `MiddleTermCache` keeps; each holds one value per summary.
const MIDDLE_TERM_CACHE_ENTRIES: usize = 4;

/// How a pair-plan query scores its candidates.
#[cfg(test)]
pub(crate) enum PlanScoring<'a> {
    /// Every candidate's exact score; `Some` holds the query's precomputed
    /// SPECTER scores of every summary (`specter_score_rows`). Tests compare
    /// the bounded scoring against it.
    Exact(Option<&'a [f64]>),
    /// Exact scores of the candidates whose upper bound can reach the top k:
    /// `specter_upper_bounds` from `specter_score_upper_bounds`, and
    /// `name_terms` from `name_score_terms` for the query's name key.
    Bounded {
        specter_upper_bounds: &'a [f32],
        name_terms: &'a [f64],
    },
}

/// The query fields the middle-initial and first-name retrieval terms read.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct QueryNameKey {
    first: String,
    has_full_first: bool,
    middle_initial_hashes: Vec<u64>,
}

impl QueryNameKey {
    pub(crate) fn of(query: &RetrievalQueryData) -> Self {
        Self {
            first: query.first.clone(),
            has_full_first: query.has_full_first,
            middle_initial_hashes: query.middle_initial_hashes.clone(),
        }
    }
}

/// Bound of `|lane f32 dot - exact dot| / (|q| |v|)` for vectors of `len`.
///
/// Each of the `DOT_LANES` lanes sums `len / DOT_LANES` products, and three
/// pairwise steps fold the lanes, so the classic bound is `gamma_m` with
/// `m = len / DOT_LANES + 4` and `gamma_m ~ m * 2^-24`, times the sum of
/// absolute products, which is at most `|q| |v|`. This returns four times that.
fn f32_dot_relative_error_bound(len: usize) -> f64 {
    let m = len.div_ceil(DOT_LANES) + 4;
    2.0 * m as f64 * f64::from(f32::EPSILON)
}

/// A cosine bound from its f32 dot. Extreme magnitudes can overflow or make
/// absolute subnormal rounding exceed the relative error budget. Leave those
/// pairs unpruned.
fn f32_cosine_upper_bound(dot: f32, query_norm: f64, vector_norm: f64, error: f64) -> f64 {
    if query_norm == 0.0 || vector_norm == 0.0 {
        return 0.0;
    }
    let magnitude = query_norm * vector_norm;
    // At 32 times the minimum normal, each subnormal rounding contributes
    // at most 2^-29 of the magnitude. The dot bound includes that slack.
    if !(32.0 * f64::from(f32::MIN_POSITIVE)..=0.5 * f64::from(f32::MAX)).contains(&magnitude)
        || !dot.is_finite()
    {
        return f64::INFINITY;
    }
    f64::from(dot) / magnitude + error
}

/// Lane f32 dot products of one query with up to five vectors of its length.
fn f32_lane_dots(query: &[f32], vectors: &[&[f32]]) -> [f32; 5] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: the running CPU supports AVX2 and FMA.
            return unsafe { f32_lane_dots_avx2([query], vectors)[0] };
        }
    }
    let mut sums = [0.0f32; 5];
    let len = query.len();
    for (slot, vector) in vectors.iter().enumerate() {
        let mut lanes = [0.0f32; DOT_LANES];
        for (index, (q, v)) in query.iter().zip(&vector[..len]).enumerate() {
            lanes[index % DOT_LANES] += q * v;
        }
        sums[slot] = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
            + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    }
    sums
}

/// Compute two query rows against the same vectors to share every vector load.
fn f32_lane_dots_pair(first: &[f32], second: &[f32], vectors: &[&[f32]]) -> ([f32; 5], [f32; 5]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: the running CPU supports AVX2 and FMA.
            let [first_dots, second_dots] = unsafe { f32_lane_dots_avx2([first, second], vectors) };
            return (first_dots, second_dots);
        }
    }
    (
        f32_lane_dots(first, vectors),
        f32_lane_dots(second, vectors),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn f32_lane_dots_avx2<const Q: usize>(
    queries: [&[f32]; Q],
    vectors: &[&[f32]],
) -> [[f32; 5]; Q] {
    match *vectors {
        [] => [[0.0; 5]; Q],
        [a] => f32_lane_dot_tile(queries, [a]),
        [a, b] => f32_lane_dot_tile(queries, [a, b]),
        [a, b, c] => f32_lane_dot_tile(queries, [a, b, c]),
        [a, b, c, d] => f32_lane_dot_tile(queries, [a, b, c, d]),
        [a, b, c, d, e, ..] => f32_lane_dot_tile(queries, [a, b, c, d, e]),
    }
}

/// Fix both tile dimensions at compile time so the accumulators stay in
/// registers. Preserve each dot's lane order, including the scalar tail.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn f32_lane_dot_tile<const Q: usize, const V: usize>(
    queries: [&[f32]; Q],
    vectors: [&[f32]; V],
) -> [[f32; 5]; Q] {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };

    let len = queries[0].len();
    debug_assert!(queries.iter().chain(vectors.iter()).all(|v| v.len() == len));
    let body = len - len % DOT_LANES;
    let mut acc = [[_mm256_setzero_ps(); V]; Q];
    for start in (0..body).step_by(DOT_LANES) {
        let q = queries.map(|values| _mm256_loadu_ps(values.as_ptr().add(start)));
        for (slot, vector) in vectors.iter().enumerate() {
            let v = _mm256_loadu_ps(vector.as_ptr().add(start));
            for row in 0..Q {
                acc[row][slot] = _mm256_fmadd_ps(q[row], v, acc[row][slot]);
            }
        }
    }
    let mut sums = [[0.0; 5]; Q];
    for row in 0..Q {
        for (slot, vector) in vectors.iter().enumerate() {
            let mut lanes = [0.0; DOT_LANES];
            _mm256_storeu_ps(lanes.as_mut_ptr(), acc[row][slot]);
            for index in body..len {
                lanes[index % DOT_LANES] += queries[row][index] * vector[index];
            }
            sums[row][slot] = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
                + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
        }
    }
    sums
}

/// The smallest f32 at or above `value`.
fn f32_at_or_above(value: f64) -> f32 {
    let rounded = value as f32;
    if f64::from(rounded) < value {
        rounded.next_up()
    } else {
        rounded
    }
}

/// Independent partial sums per dot product; a multiple of every SIMD width.
const DOT_LANES: usize = 8;

/// Dot products of `query` with N equal-length vectors in one pass, in f64.
///
/// Retrieval scores every component for every query, so these sums are most of
/// incremental planning's CPU time. Each product keeps `DOT_LANES` partial sums
/// that the compiler vectorizes, then folds them in a fixed order, so results
/// are deterministic. The order differs from a sequential sum, so values can
/// differ from `cosine_sim_with_norms` by about 1e-15 relative; scores are
/// rounded to f32 afterwards, and retrieval only ranks them.
fn fused_dot_products<const N: usize>(query: &[f32], vectors: [&[f32]; N]) -> [f64; N] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the running CPU supports AVX2.
            return unsafe { fused_dot_products_avx2(query, vectors) };
        }
    }
    lane_dot_products(query, vectors)
}

/// `lane_dot_products` with AVX2 intrinsics. Lanes 0-3 and 4-7 of each sum live
/// in two 256-bit registers and take the same separate multiply and add, so the
/// results equal the portable code on every CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fused_dot_products_avx2<const N: usize>(query: &[f32], vectors: [&[f32]; N]) -> [f64; N] {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_castps256_ps128, _mm256_cvtps_pd, _mm256_extractf128_ps,
        _mm256_loadu_ps, _mm256_mul_pd, _mm256_setzero_pd, _mm256_storeu_pd,
    };
    let len = query.len();
    let vectors = vectors.map(|vector| &vector[..len]);
    let body = len - len % DOT_LANES;
    let mut low = [_mm256_setzero_pd(); N];
    let mut high = [_mm256_setzero_pd(); N];
    let mut start = 0;
    while start < body {
        let q = _mm256_loadu_ps(query.as_ptr().add(start));
        let q_low = _mm256_cvtps_pd(_mm256_castps256_ps128(q));
        let q_high = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(q));
        for k in 0..N {
            let v = _mm256_loadu_ps(vectors[k].as_ptr().add(start));
            low[k] = _mm256_add_pd(
                low[k],
                _mm256_mul_pd(q_low, _mm256_cvtps_pd(_mm256_castps256_ps128(v))),
            );
            high[k] = _mm256_add_pd(
                high[k],
                _mm256_mul_pd(q_high, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v))),
            );
        }
        start += DOT_LANES;
    }
    let mut sums = [0.0f64; N];
    for k in 0..N {
        let mut partial = [0.0f64; DOT_LANES];
        _mm256_storeu_pd(partial.as_mut_ptr(), low[k]);
        _mm256_storeu_pd(partial.as_mut_ptr().add(4), high[k]);
        sums[k] = fold_lanes(&partial, query, vectors[k], body);
    }
    sums
}

/// Fixed-order fold of the lane sums, then the remainder in index order.
#[inline(always)]
fn fold_lanes(partial: &[f64; DOT_LANES], query: &[f32], vector: &[f32], body: usize) -> f64 {
    let mut sum = ((partial[0] + partial[1]) + (partial[2] + partial[3]))
        + ((partial[4] + partial[5]) + (partial[6] + partial[7]));
    for i in body..query.len() {
        sum += f64::from(query[i]) * f64::from(vector[i]);
    }
    sum
}

/// Dot products of one f64 query with up to five f64 vectors.
///
/// Each product is summed exactly as `fused_dot_products` sums it: the same
/// `DOT_LANES` partial sums, each a separate multiply then add, folded in the
/// same order. Widening f32 to f64 is exact, so the query and the vectors are
/// widened once and the results match bit for bit. Every vector has the
/// query's length.
#[cfg(test)]
fn vector_group_dot_products(query: &[f64], vectors: &[&[f64]]) -> [f64; 5] {
    fn pad<const N: usize>(values: [f64; N]) -> [f64; 5] {
        let mut padded = [0.0f64; 5];
        padded[..N].copy_from_slice(&values);
        padded
    }
    match vectors.len() {
        0 => [0.0; 5],
        1 => pad(vector_group_dots::<1>(query, [vectors[0]])),
        2 => pad(vector_group_dots::<2>(query, [vectors[0], vectors[1]])),
        3 => pad(vector_group_dots::<3>(
            query,
            [vectors[0], vectors[1], vectors[2]],
        )),
        4 => pad(vector_group_dots::<4>(
            query,
            [vectors[0], vectors[1], vectors[2], vectors[3]],
        )),
        _ => vector_group_dots::<5>(
            query,
            [vectors[0], vectors[1], vectors[2], vectors[3], vectors[4]],
        ),
    }
}

#[cfg(test)]
fn vector_group_dots<const V: usize>(query: &[f64], vectors: [&[f64]; V]) -> [f64; V] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the running CPU supports AVX2.
            return unsafe { vector_group_dots_avx2(query, vectors) };
        }
    }
    vectors.map(|vector| grouped_dots_portable::<1>([query], vector)[0])
}

/// `vector_group_dots` with AVX2 intrinsics: the query chunk is loaded once
/// for all vectors, and each vector's lanes 0-3 and 4-7 take the same separate
/// multiply and add as the portable code.
#[cfg(test)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vector_group_dots_avx2<const V: usize>(query: &[f64], vectors: [&[f64]; V]) -> [f64; V] {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_setzero_pd, _mm256_storeu_pd,
    };
    let len = query.len();
    let vectors = vectors.map(|vector| &vector[..len]);
    let body = len - len % DOT_LANES;
    let mut low = [_mm256_setzero_pd(); V];
    let mut high = [_mm256_setzero_pd(); V];
    let mut start = 0;
    while start < body {
        let q_low = _mm256_loadu_pd(query.as_ptr().add(start));
        let q_high = _mm256_loadu_pd(query.as_ptr().add(start + 4));
        for v in 0..V {
            let v_low = _mm256_loadu_pd(vectors[v].as_ptr().add(start));
            let v_high = _mm256_loadu_pd(vectors[v].as_ptr().add(start + 4));
            low[v] = _mm256_add_pd(low[v], _mm256_mul_pd(q_low, v_low));
            high[v] = _mm256_add_pd(high[v], _mm256_mul_pd(q_high, v_high));
        }
        start += DOT_LANES;
    }
    let mut sums = [0.0f64; V];
    for v in 0..V {
        let mut partial = [0.0f64; DOT_LANES];
        _mm256_storeu_pd(partial.as_mut_ptr(), low[v]);
        _mm256_storeu_pd(partial.as_mut_ptr().add(4), high[v]);
        sums[v] = fold_lanes_f64(&partial, query, vectors[v], body);
    }
    sums
}

#[cfg(test)]
#[inline(always)]
fn grouped_dots_portable<const Q: usize>(queries: [&[f64]; Q], vector: &[f64]) -> [f64; Q] {
    let len = vector.len();
    let queries = queries.map(|query| &query[..len]);
    let body = len - len % DOT_LANES;
    let mut lanes = [[0.0f64; DOT_LANES]; Q];
    for (chunk_index, vector_chunk) in vector[..body].chunks_exact(DOT_LANES).enumerate() {
        let start = chunk_index * DOT_LANES;
        for q in 0..Q {
            for lane in 0..DOT_LANES {
                lanes[q][lane] += queries[q][start + lane] * vector_chunk[lane];
            }
        }
    }
    let mut sums = [0.0f64; Q];
    for q in 0..Q {
        sums[q] = fold_lanes_f64(&lanes[q], queries[q], vector, body);
    }
    sums
}

/// `fold_lanes` for a query and a vector already widened to f64.
#[cfg(test)]
#[inline(always)]
fn fold_lanes_f64(partial: &[f64; DOT_LANES], query: &[f64], vector: &[f64], body: usize) -> f64 {
    let mut sum = ((partial[0] + partial[1]) + (partial[2] + partial[3]))
        + ((partial[4] + partial[5]) + (partial[6] + partial[7]));
    for i in body..vector.len() {
        sum += query[i] * vector[i];
    }
    sum
}

#[inline(always)]
fn lane_dot_products<const N: usize>(query: &[f32], vectors: [&[f32]; N]) -> [f64; N] {
    let len = query.len();
    let vectors = vectors.map(|vector| &vector[..len]);
    let body = len - len % DOT_LANES;
    let mut lanes = [[0.0f64; DOT_LANES]; N];
    for (chunk_index, query_chunk) in query[..body].chunks_exact(DOT_LANES).enumerate() {
        let start = chunk_index * DOT_LANES;
        let mut q = [0.0f64; DOT_LANES];
        for (lane, value) in q.iter_mut().zip(query_chunk) {
            *lane = f64::from(*value);
        }
        for k in 0..N {
            let vector_chunk = &vectors[k][start..start + DOT_LANES];
            for lane in 0..DOT_LANES {
                lanes[k][lane] += q[lane] * f64::from(vector_chunk[lane]);
            }
        }
    }
    let mut sums = [0.0f64; N];
    for k in 0..N {
        sums[k] = fold_lanes(&lanes[k], query, vectors[k], body);
    }
    sums
}

/// Cosines of `query` with the summary's centroid and exemplars, computed together.
///
/// Returns the same value as `centroid.max(specter_exemplar_score(..))` did in
/// `hybrid_centroid_score`: each cosine follows `cosine_sim_with_norms`
/// (NaN on a length mismatch, 0.0 for a zero norm), and the maxima fold in the
/// same order. Retrieval scores every component for every query, so this loop
/// is the largest CPU cost of incremental planning.
fn fused_specter_score(query: &RetrievalQueryData, summary: &RetrievalSummaryData) -> f64 {
    let (Some(query_specter), Some(query_norm)) = (query.specter.as_ref(), query.specter_norm)
    else {
        return 0.0;
    };
    let query_specter = &query_specter[..];
    let centroid = match (
        summary.specter_centroid.as_ref(),
        summary.specter_centroid_norm,
    ) {
        (Some(vector), Some(norm)) => Some((&vector[..], norm)),
        _ => None,
    };
    let centroid_slots = usize::from(centroid.is_some());
    if summary.exemplar_vectors.len() + centroid_slots > 5 {
        // More vectors than the fused kernel holds: use the reference path.
        let centroid_score = centroid
            .map(|(vector, norm)| cosine_sim_with_norms(query_specter, query_norm, vector, norm))
            .unwrap_or(0.0);
        return centroid_score.max(specter_exemplar_score(query, summary));
    }
    // Slot 0 is the centroid when present; the exemplars follow in order.
    let mut vectors: [&[f32]; 5] = [&[]; 5];
    let mut norms = [0.0f64; 5];
    let mut count = 0;
    if let Some((vector, norm)) = centroid {
        vectors[0] = vector;
        norms[0] = norm;
        count = 1;
    }
    let first_exemplar = count;
    for (vector, norm) in summary
        .exemplar_vectors
        .iter()
        .zip(summary.exemplar_norms.iter())
    {
        vectors[count] = &vector[..];
        norms[count] = *norm;
        count += 1;
    }
    let len = query_specter.len();
    // Equal-length vectors are summed in the fused pass; others become NaN below.
    let mut fused_slots = [0usize; 5];
    let mut fused_vectors: [&[f32]; 5] = [&[]; 5];
    let mut fused_count = 0;
    for slot in 0..count {
        if vectors[slot].len() == len {
            fused_slots[fused_count] = slot;
            fused_vectors[fused_count] = vectors[slot];
            fused_count += 1;
        }
    }
    let v = fused_vectors;
    let sums: [f64; 5] = match fused_count {
        0 => [0.0; 5],
        1 => pad(fused_dot_products(query_specter, [v[0]])),
        2 => pad(fused_dot_products(query_specter, [v[0], v[1]])),
        3 => pad(fused_dot_products(query_specter, [v[0], v[1], v[2]])),
        4 => pad(fused_dot_products(query_specter, [v[0], v[1], v[2], v[3]])),
        _ => fused_dot_products(query_specter, [v[0], v[1], v[2], v[3], v[4]]),
    };
    let mut dots = [0.0f64; 5];
    for index in 0..fused_count {
        dots[fused_slots[index]] = sums[index];
    }
    let cosine = |slot: usize| -> f64 {
        if vectors[slot].len() != len {
            f64::NAN
        } else if query_norm == 0.0 || norms[slot] == 0.0 {
            0.0
        } else {
            dots[slot] / (query_norm * norms[slot])
        }
    };
    let centroid_score = if centroid.is_some() { cosine(0) } else { 0.0 };
    let exemplar_score = (first_exemplar..count).map(cosine).fold(0.0f64, f64::max);
    centroid_score.max(exemplar_score)
}

fn pad<const N: usize>(values: [f64; N]) -> [f64; 5] {
    let mut padded = [0.0f64; 5];
    padded[..N].copy_from_slice(&values);
    padded
}

pub(crate) fn specter_exemplar_score(
    query: &RetrievalQueryData,
    summary: &RetrievalSummaryData,
) -> f64 {
    let (Some(query_specter), Some(query_norm)) = (query.specter.as_ref(), query.specter_norm)
    else {
        return 0.0;
    };
    summary
        .exemplar_vectors
        .iter()
        .zip(summary.exemplar_norms.iter())
        .map(|(vector, norm)| cosine_sim_with_norms(query_specter, query_norm, vector, *norm))
        .fold(0.0f64, f64::max)
}

/// Hybrid centroid score of one summary, looked up directly in its counters.
pub(crate) fn score_hybrid_centroid_query(
    query: &RetrievalQueryData,
    summary: &RetrievalSummaryData,
    coauthor_cluster_df: &HashMap<u64, usize>,
    non_mega_coauthor_cluster_df: &HashMap<u64, usize>,
    affiliation_cluster_df: &HashMap<u64, usize>,
    total_summary_count: usize,
) -> f32 {
    let prepared = PreparedQuery::new(
        query,
        coauthor_cluster_df,
        non_mega_coauthor_cluster_df,
        affiliation_cluster_df,
        total_summary_count,
    );
    let overlap = component_overlap(query, &prepared, summary);
    let (coauthor_score, affiliation_score) = overlap_scores(query, &prepared, summary, &overlap);
    hybrid_centroid_score(
        query,
        summary,
        coauthor_score,
        affiliation_score,
        fused_specter_score(query, summary),
    )
}

/// Weighted sum of the hybrid score terms, given the two overlap scores.
fn hybrid_centroid_score(
    query: &RetrievalQueryData,
    summary: &RetrievalSummaryData,
    coauthor_score: f64,
    affiliation_score: f64,
    specter_score: f64,
) -> f32 {
    let weights = if query.has_full_first {
        DEFAULT_HYBRID_CENTROID_WEIGHTS
    } else {
        DEFAULT_INITIAL_ONLY_HYBRID_CENTROID_WEIGHTS
    };
    let middle_score = middle_initial_score_hashes(
        &query.middle_initial_hashes,
        &summary.middle_initial_counts,
        summary.size,
    );
    let first_name_score = first_name_score_mode(
        &query.first,
        &summary.first_name_counts,
        summary.size,
        if query.has_full_first {
            RetrievalFirstNameMode::ExactThenPrefixHalf
        } else {
            RetrievalFirstNameMode::Prefix
        },
    );
    (weights.centroid * specter_score
        + weights.coauthor * coauthor_score
        + weights.affiliation * affiliation_score
        + weights.middle * middle_score
        + weights.first_name * first_name_score) as f32
}

pub(crate) fn chooser_summary_features(
    query: &RetrievalQueryData,
    summary: &RetrievalSummaryData,
) -> [f32; 8] {
    // Retrieval scoring shares this score and needs a number; the row signal needs NaN when missing.
    let middle_missing = query.middle_initial_hashes.is_empty()
        || summary.size == 0
        || summary
            .middle_initial_counts
            .as_ref()
            .is_none_or(|counter| counter.is_empty());
    let middle_score = if middle_missing {
        f32::NAN
    } else {
        middle_initial_score_hashes(
            &query.middle_initial_hashes,
            &summary.middle_initial_counts,
            summary.size,
        ) as f32
    };
    let affiliation_score = counter_query_overlap_hashes(
        &query.affiliation_hashes,
        &summary.affiliation_counts,
        summary.size,
    ) as f32;
    let coauthor_score = counter_query_overlap_hashes(
        &query.coauthor_hashes,
        &summary.coauthor_counts,
        summary.size,
    ) as f32;
    let venue_score =
        counter_query_overlap_hashes(&query.venue_hashes, &summary.venue_counts, summary.size)
            as f32;
    let year_score_value = year_score(query.year, summary) as f32;
    let title_score =
        counter_query_overlap_hashes(&query.title_hashes, &summary.title_counts, summary.size)
            as f32;
    let (specter_centroid_score, specter_exemplar_score) = chooser_specter_scores(query, summary);
    [
        middle_score,
        affiliation_score,
        coauthor_score,
        venue_score,
        year_score_value,
        title_score,
        specter_centroid_score,
        specter_exemplar_score,
    ]
}

/// The chooser's centroid cosine and best exemplar cosine (at least 0.0), as f32.
///
/// A vector that is absent, all zero, non-finite or of another length is missing,
/// as in the pairwise SPECTER feature. Each score is NaN when no cosine is defined.
///
/// Each defined cosine equals `cosine_sim_with_norms`, bit for bit. Each dot keeps
/// its sequential f64 sum; the sums run side by side, so their add latencies overlap.
fn chooser_specter_scores(
    query: &RetrievalQueryData,
    summary: &RetrievalSummaryData,
) -> (f32, f32) {
    let (Some(query_specter), Some(query_norm)) = (query.specter.as_ref(), query.specter_norm)
    else {
        return (f32::NAN, f32::NAN);
    };
    if query_norm == 0.0 || !query_norm.is_finite() {
        return (f32::NAN, f32::NAN);
    }
    let query_specter: &[f32] = query_specter;
    let len = query_specter.len();
    let centroid = match (
        summary.specter_centroid.as_ref(),
        summary.specter_centroid_norm,
    ) {
        (Some(vector), Some(norm)) => Some((&vector[..], norm)),
        _ => None,
    };
    // Cosines `cosine_sim_with_norms` returns without a dot are set here;
    // the others are filled from the side-by-side sums below.
    let mut vectors: Vec<(&[f32], f64)> = Vec::with_capacity(1 + summary.exemplar_vectors.len());
    vectors.extend(centroid);
    vectors.extend(
        summary
            .exemplar_vectors
            .iter()
            .map(|vector| &vector[..])
            .zip(summary.exemplar_norms.iter().copied()),
    );
    let mut cosines = vec![0.0f64; vectors.len()];
    let mut dotted: [usize; SEQUENTIAL_DOT_GROUP] = [0; SEQUENTIAL_DOT_GROUP];
    let mut group = 0;
    let flush = |dotted: &[usize], cosines: &mut [f64]| {
        let mut group_vectors: [&[f32]; SEQUENTIAL_DOT_GROUP] = [&[]; SEQUENTIAL_DOT_GROUP];
        for (slot, &index) in dotted.iter().enumerate() {
            group_vectors[slot] = vectors[index].0;
        }
        let dots = sequential_dots(query_specter, &group_vectors[..dotted.len()]);
        for (slot, &index) in dotted.iter().enumerate() {
            cosines[index] = dots[slot] / (query_norm * vectors[index].1);
        }
    };
    for (index, &(vector, norm)) in vectors.iter().enumerate() {
        if vector.len() != len || norm == 0.0 {
            // A mismatched or all-zero vector is missing.
            cosines[index] = f64::NAN;
        } else {
            dotted[group] = index;
            group += 1;
            if group == SEQUENTIAL_DOT_GROUP {
                flush(&dotted, &mut cosines);
                group = 0;
            }
        }
    }
    if group > 0 {
        flush(&dotted[..group], &mut cosines);
    }
    let exemplar_start = usize::from(centroid.is_some());
    let centroid_score = if centroid.is_some() {
        cosines[0]
    } else {
        f64::NAN
    };
    // The best defined exemplar cosine, floored at 0.0; NaN when none is defined.
    let mut defined = cosines[exemplar_start..]
        .iter()
        .copied()
        .filter(|cosine| !cosine.is_nan())
        .peekable();
    let exemplar_score = if defined.peek().is_none() {
        f64::NAN
    } else {
        defined.fold(0.0f64, f64::max)
    };
    (centroid_score as f32, exemplar_score as f32)
}

/// Vectors whose sequential dots `sequential_dots` sums side by side.
const SEQUENTIAL_DOT_GROUP: usize = 5;

/// `dot_f32_as_f64_scalar(query, vector)` for each of up to
/// `SEQUENTIAL_DOT_GROUP` vectors of the query's length, bit for bit.
fn sequential_dots(query: &[f32], vectors: &[&[f32]]) -> [f64; SEQUENTIAL_DOT_GROUP] {
    fn group<const N: usize>(query: &[f32], vectors: &[&[f32]]) -> [f64; SEQUENTIAL_DOT_GROUP] {
        let len = query.len();
        let vectors: [&[f32]; N] = std::array::from_fn(|slot| &vectors[slot][..len]);
        let mut sums = [0.0f64; N];
        for (index, value) in query.iter().enumerate() {
            let value = f64::from(*value);
            for slot in 0..N {
                sums[slot] += value * f64::from(vectors[slot][index]);
            }
        }
        let mut padded = [0.0f64; SEQUENTIAL_DOT_GROUP];
        padded[..N].copy_from_slice(&sums);
        padded
    }
    match vectors.len() {
        0 => [0.0; SEQUENTIAL_DOT_GROUP],
        1 => group::<1>(query, vectors),
        2 => group::<2>(query, vectors),
        3 => group::<3>(query, vectors),
        4 => group::<4>(query, vectors),
        _ => group::<5>(query, vectors),
    }
}

pub(crate) fn checked_retrieved_row_index(
    base_row_index: u32,
    local_row_index: usize,
) -> PyResult<u32> {
    let local_row_index = u32::try_from(local_row_index).map_err(|_| {
        pyo3::exceptions::PyOverflowError::new_err("retrieved candidate row count exceeds u32")
    })?;
    base_row_index.checked_add(local_row_index).ok_or_else(|| {
        pyo3::exceptions::PyOverflowError::new_err("retrieved candidate row count exceeds u32")
    })
}

pub(crate) fn validate_positive_top_k(top_k: usize) -> PyResult<()> {
    if top_k == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "top_k must be positive",
        ));
    }
    Ok(())
}

pub(crate) fn validate_retrieval_rank_top_k(top_k: usize) -> PyResult<()> {
    validate_positive_top_k(top_k)?;
    if top_k > u16::MAX as usize {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "top_k must be <= {} because retrieval_ranks are stored as uint16",
            u16::MAX
        )));
    }
    Ok(())
}

pub(crate) fn retrieval_rank_from_zero_based_offset(
    rank_offset: usize,
    context: &str,
) -> Result<u16, RetrievalError> {
    let one_based_rank = rank_offset.checked_add(1).ok_or_else(|| {
        RetrievalError::Overflow(format!("{context} retrieval rank overflowed usize"))
    })?;
    u16::try_from(one_based_rank).map_err(|_| {
        RetrievalError::Overflow(format!(
            "{context} produced retrieval rank {one_based_rank}, but retrieval_ranks are stored as uint16 and support ranks in [1, {}]",
            u16::MAX
        ))
    })
}

#[cfg(test)]
mod overlap_index_tests {
    //! Indexed and prepared overlap scoring against verbatim copies of the
    //! per-component scoring they replaced.

    use super::*;
    use crate::retrieval_overlap::rescues_mega_coauthors;

    // Verbatim copies of the replaced scoring (2121a38), renamed.
    fn reference_weighted_counter_query_overlap(
        query_terms: &[RetrievalQueryTerm],
        counter: &Option<CounterData>,
        size: usize,
        df_map: &HashMap<u64, usize>,
        total_summary_count: usize,
        config: RetrievalOverlapConfig,
    ) -> f64 {
        let Some(counter_data) = counter.as_ref() else {
            return 0.0;
        };
        if size == 0 || query_terms.is_empty() || counter_data.is_empty() {
            return 0.0;
        }
        let mut numerator = 0.0f64;
        let mut denominator = 0.0f64;
        for term in query_terms {
            let query_weight = overlap_query_term_weight(term, df_map, total_summary_count, config);
            if query_weight <= 0.0 {
                continue;
            }
            denominator += query_weight;
            if let Ok(index) = counter_data.keys.binary_search(&term.hash) {
                let mut contribution = (counter_data.values[index] as f64) / (size as f64);
                if let Some(cap) = config.per_term_cap {
                    contribution = contribution.min(cap);
                }
                numerator += query_weight * contribution;
            }
        }
        if denominator <= 0.0 {
            return 0.0;
        }
        let mut score = numerator / denominator;
        if let Some(cap) = config.total_cap {
            score = score.min(cap);
        }
        score
    }

    fn reference_query_counter_overlap_count(
        query_terms: &[RetrievalQueryTerm],
        counter: &Option<CounterData>,
    ) -> usize {
        let Some(counter_data) = counter.as_ref() else {
            return 0;
        };
        query_terms
            .iter()
            .filter(|term| counter_data.keys.binary_search(&term.hash).is_ok())
            .count()
    }

    fn reference_should_rescue_candidate_mega_coauthors(
        query: &RetrievalQueryData,
        summary: &RetrievalSummaryData,
    ) -> bool {
        if summary.max_paper_author_count < RETRIEVAL_MEGA_AUTHOR_THRESHOLD
            || query.coauthor_terms.is_empty()
        {
            return false;
        }

        let full_overlap =
            reference_query_counter_overlap_count(&query.coauthor_terms, &summary.coauthor_counts);
        if full_overlap < 3 {
            return false;
        }
        let filtered_overlap = reference_query_counter_overlap_count(
            &query.coauthor_terms,
            &summary.non_mega_coauthor_counts,
        );
        if full_overlap <= filtered_overlap {
            return false;
        }

        (full_overlap as f64) / (query.coauthor_terms.len() as f64) >= 0.995
    }

    fn reference_score_hybrid_centroid_query(
        query: &RetrievalQueryData,
        summary: &RetrievalSummaryData,
        coauthor_cluster_df: &HashMap<u64, usize>,
        non_mega_coauthor_cluster_df: &HashMap<u64, usize>,
        affiliation_cluster_df: &HashMap<u64, usize>,
        total_summary_count: usize,
    ) -> f32 {
        let weights = if query.has_full_first {
            DEFAULT_HYBRID_CENTROID_WEIGHTS
        } else {
            DEFAULT_INITIAL_ONLY_HYBRID_CENTROID_WEIGHTS
        };
        let use_non_mega_coauthor_counter = summary.max_paper_author_count
            >= RETRIEVAL_MEGA_AUTHOR_THRESHOLD
            && !reference_should_rescue_candidate_mega_coauthors(query, summary);
        let (coauthor_counts, coauthor_df) = if use_non_mega_coauthor_counter {
            (
                &summary.non_mega_coauthor_counts,
                non_mega_coauthor_cluster_df,
            )
        } else {
            (&summary.coauthor_counts, coauthor_cluster_df)
        };
        let coauthor_score = reference_weighted_counter_query_overlap(
            &query.coauthor_terms,
            coauthor_counts,
            summary.size,
            coauthor_df,
            total_summary_count,
            COAUTHOR_OVERLAP_CONFIG,
        );
        let affiliation_score = reference_weighted_counter_query_overlap(
            &query.affiliation_terms,
            &summary.affiliation_counts,
            summary.size,
            affiliation_cluster_df,
            total_summary_count,
            AFFILIATION_OVERLAP_CONFIG,
        );
        let middle_score = middle_initial_score_hashes(
            &query.middle_initial_hashes,
            &summary.middle_initial_counts,
            summary.size,
        );
        let first_name_score = first_name_score_mode(
            &query.first,
            &summary.first_name_counts,
            summary.size,
            if query.has_full_first {
                RetrievalFirstNameMode::ExactThenPrefixHalf
            } else {
                RetrievalFirstNameMode::Prefix
            },
        );
        let centroid_score = match (
            query.specter.as_ref(),
            query.specter_norm,
            summary.specter_centroid.as_ref(),
            summary.specter_centroid_norm,
        ) {
            (Some(query_specter), Some(query_norm), Some(summary_specter), Some(summary_norm)) => {
                cosine_sim_with_norms(query_specter, query_norm, summary_specter, summary_norm)
            }
            _ => 0.0,
        };
        let exemplar_score = specter_exemplar_score(query, summary);
        let specter_score = centroid_score.max(exemplar_score);
        (weights.centroid * specter_score
            + weights.coauthor * coauthor_score
            + weights.affiliation * affiliation_score
            + weights.middle * middle_score
            + weights.first_name * first_name_score) as f32
    }

    struct Lcg(u64);

    impl Lcg {
        fn below(&mut self, bound: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) % bound
        }
    }

    fn counter(mut entries: Vec<(u64, f32)>) -> Option<CounterData> {
        entries.sort_unstable_by_key(|entry| entry.0);
        entries.dedup_by_key(|entry| entry.0);
        let sum = entries.iter().map(|entry| entry.1).sum();
        Some(CounterData::new(entries, sum))
    }

    fn random_counter(
        rng: &mut Lcg,
        universe: u64,
        max_terms: u64,
        size: usize,
    ) -> Option<CounterData> {
        match rng.below(10) {
            0 => None,
            1 => Some(CounterData::new(Vec::new(), 0.0)),
            _ => counter(
                (0..1 + rng.below(max_terms))
                    .map(|_| {
                        (
                            rng.below(universe),
                            1.0 + rng.below(size.max(1) as u64) as f32,
                        )
                    })
                    .collect(),
            ),
        }
    }

    fn vector(rng: &mut Lcg) -> Vec<f32> {
        (0..8)
            .map(|_| rng.below(1000) as f32 / 500.0 - 1.0)
            .collect()
    }

    fn summary(rng: &mut Lcg, key: String) -> RetrievalSummaryData {
        let size = [0usize, 1, 2, 3, 7, 40][rng.below(6) as usize];
        let coauthor_counts = random_counter(rng, 300, 120, size);
        // Non-mega counters keep a subset of the full counter's terms, as built.
        let non_mega_coauthor_counts = coauthor_counts.as_ref().and_then(|full| {
            let kept: Vec<(u64, f32)> = full
                .iter()
                .map(|(key, value)| (*key, *value))
                .filter(|_| rng.below(3) != 0)
                .collect();
            if kept.is_empty() {
                None
            } else {
                counter(kept)
            }
        });
        let specter_centroid = (rng.below(3) != 0).then(|| vector(rng));
        let exemplar_vectors: Vec<Vec<f32>> = (0..rng.below(3)).map(|_| vector(rng)).collect();
        RetrievalSummaryData {
            component_key: key,
            size,
            first_name_counts: vec![("anna".to_string(), 1), ("jian".to_string(), 2)],
            middle_initial_counts: random_counter(rng, 4, 2, size),
            coauthor_counts,
            non_mega_coauthor_counts,
            affiliation_counts: random_counter(rng, 60, 20, size),
            venue_counts: None,
            title_counts: None,
            max_paper_author_count: [3usize, 49, 50, 3000][rng.below(4) as usize],
            year_min: None,
            year_max: None,
            year_mean: None,
            orcid_hashes: Vec::new(),
            specter_centroid_norm: specter_centroid
                .as_ref()
                .map(|values| vector_norm_f32(values)),
            specter_centroid,
            exemplar_norms: exemplar_vectors
                .iter()
                .map(|values| vector_norm_f32(values))
                .collect(),
            exemplar_vectors,
        }
    }

    fn terms(hashes: impl IntoIterator<Item = u64>, rng: &mut Lcg) -> Vec<RetrievalQueryTerm> {
        hashes
            .into_iter()
            .map(|hash| RetrievalQueryTerm {
                hash,
                // A token count of 0 has weight 0, which the numerator skips.
                token_count: [0u8, 1, 1, 2][rng.below(4) as usize],
            })
            .collect()
    }

    fn query(rng: &mut Lcg, coauthor_terms: Vec<RetrievalQueryTerm>) -> RetrievalQueryData {
        let affiliation_terms = terms(
            (0..rng.below(8)).map(|_| rng.below(60)).collect::<Vec<_>>(),
            rng,
        );
        let specter = (rng.below(4) != 0).then(|| vector(rng));
        RetrievalQueryData {
            first: ["anna", "a", "jian"][rng.below(3) as usize].to_string(),
            has_full_first: rng.below(2) == 0,
            middle_initial_hashes: Vec::new(),
            coauthor_hashes: coauthor_terms.iter().map(|term| term.hash).collect(),
            coauthor_terms,
            affiliation_hashes: affiliation_terms.iter().map(|term| term.hash).collect(),
            affiliation_terms,
            venue_hashes: Vec::new(),
            title_hashes: Vec::new(),
            year: None,
            orcid_hash: None,
            specter_norm: specter.as_ref().map(|values| vector_norm_f32(values)),
            specter: specter.map(|values| Arc::new(values.into())),
        }
    }

    /// Random summaries, identical twins whose scores tie and are ordered by
    /// key, and rescue-rule edge cases for a 200-term query over hashes
    /// 1000..1200.
    fn synthetic_summaries() -> Vec<RetrievalSummaryData> {
        let mut rng = Lcg(5);
        let mut summaries: Vec<RetrievalSummaryData> = (0..300)
            .map(|index| summary(&mut rng, format!("c{index:03}")))
            .collect();
        for index in 0..20 {
            let mut twin = summaries[index].clone();
            twin.component_key = format!("b{index:03}");
            summaries.push(twin);
        }
        // (full, non-mega) hits of the 200-term query: 199/0 is a ratio of
        // exactly 0.995, 198/0 is below it, 2/0 has too few hits, 199/199 gains
        // nothing over the non-mega counter.
        for (label, full, filtered) in [
            ("r199", 199u64, 0u64),
            ("r198", 198, 0),
            ("r002", 2, 0),
            ("r199eq", 199, 199),
        ] {
            let mut rescue = summary(&mut rng, label.to_string());
            rescue.size = 5;
            rescue.max_paper_author_count = 1000;
            rescue.coauthor_counts = counter(
                (1000..1000 + full)
                    .map(|hash| (hash, 2.0))
                    .chain([(7, 1.0)])
                    .collect(),
            );
            rescue.non_mega_coauthor_counts = counter(
                (1000..1000 + filtered)
                    .map(|hash| (hash, 1.0))
                    .chain([(7, 1.0)])
                    .collect(),
            );
            summaries.push(rescue);
        }
        summaries
    }

    fn synthetic_queries() -> Vec<RetrievalQueryData> {
        let mut rng = Lcg(17);
        let mut queries = Vec::new();
        for count in [0u64, 1, 3, 6, 40, 250] {
            for _ in 0..4 {
                let mut hashes: Vec<u64> = (0..count).map(|_| rng.below(300)).collect();
                hashes.sort_unstable();
                hashes.dedup();
                let coauthor_terms = terms(hashes, &mut rng);
                queries.push(query(&mut rng, coauthor_terms));
            }
        }
        // Unsorted query terms with a repeated hash.
        let repeated = terms([9, 3, 9, 250, 1], &mut rng);
        queries.push(query(&mut rng, repeated));
        let unit_terms = |hashes: std::ops::Range<u64>| -> Vec<RetrievalQueryTerm> {
            hashes
                .map(|hash| RetrievalQueryTerm {
                    hash,
                    token_count: 1,
                })
                .collect()
        };
        queries.push(query(&mut rng, unit_terms(1000..1200)));
        queries.push(query(&mut rng, unit_terms(1000..1003)));
        queries
    }

    fn reference_ranking(
        retriever: &RustHybridCentroidRetriever,
        query: &RetrievalQueryData,
    ) -> Vec<(String, u32)> {
        let mut scored: Vec<(String, f32)> = retriever
            .summaries
            .iter()
            .map(|summary| {
                (
                    summary.component_key.clone(),
                    reference_score_hybrid_centroid_query(
                        query,
                        summary,
                        &retriever.coauthor_cluster_df,
                        &retriever.non_mega_coauthor_cluster_df,
                        &retriever.affiliation_cluster_df,
                        retriever.summaries.len(),
                    ),
                )
            })
            .collect();
        scored.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        scored
            .into_iter()
            .map(|(key, score)| (key, score.to_bits()))
            .collect()
    }

    #[test]
    fn direct_and_indexed_scores_match_the_replaced_scoring_bit_for_bit() {
        let retriever = RustHybridCentroidRetriever::from_summaries(synthetic_summaries(), true)
            .expect("retriever");
        let (mut rescued, mut non_mega, mut positive) = (0usize, 0usize, 0usize);
        for query in synthetic_queries() {
            let prepared = retriever.prepare_query(&query);
            let overlaps = retriever.overlap_index().component_overlaps(
                &query,
                &prepared,
                retriever.summaries.len(),
            );
            for (index, summary) in retriever.summaries.iter().enumerate() {
                let reference = reference_score_hybrid_centroid_query(
                    &query,
                    summary,
                    &retriever.coauthor_cluster_df,
                    &retriever.non_mega_coauthor_cluster_df,
                    &retriever.affiliation_cluster_df,
                    retriever.summaries.len(),
                );
                let direct = score_hybrid_centroid_query(
                    &query,
                    summary,
                    &retriever.coauthor_cluster_df,
                    &retriever.non_mega_coauthor_cluster_df,
                    &retriever.affiliation_cluster_df,
                    retriever.summaries.len(),
                );
                let indexed = retriever
                    .score_candidate(&query, &prepared, &overlaps, index, None, None, None);
                assert_eq!(
                    direct.to_bits(),
                    reference.to_bits(),
                    "{}",
                    summary.component_key
                );
                assert_eq!(
                    indexed.to_bits(),
                    reference.to_bits(),
                    "{}",
                    summary.component_key
                );

                // The f64 overlap scores match too, before the final f32 rounding.
                let mega = summary.max_paper_author_count >= RETRIEVAL_MEGA_AUTHOR_THRESHOLD;
                let rescue = reference_should_rescue_candidate_mega_coauthors(&query, summary);
                let (coauthor_counts, coauthor_df) = if mega && !rescue {
                    (
                        &summary.non_mega_coauthor_counts,
                        &retriever.non_mega_coauthor_cluster_df,
                    )
                } else {
                    (&summary.coauthor_counts, &retriever.coauthor_cluster_df)
                };
                let reference_scores = (
                    reference_weighted_counter_query_overlap(
                        &query.coauthor_terms,
                        coauthor_counts,
                        summary.size,
                        coauthor_df,
                        retriever.summaries.len(),
                        COAUTHOR_OVERLAP_CONFIG,
                    )
                    .to_bits(),
                    reference_weighted_counter_query_overlap(
                        &query.affiliation_terms,
                        &summary.affiliation_counts,
                        summary.size,
                        &retriever.affiliation_cluster_df,
                        retriever.summaries.len(),
                        AFFILIATION_OVERLAP_CONFIG,
                    )
                    .to_bits(),
                );
                let direct_overlap = component_overlap(&query, &prepared, summary);
                let direct_scores = overlap_scores(&query, &prepared, summary, &direct_overlap);
                let indexed_scores = overlap_scores(&query, &prepared, summary, &overlaps[index]);
                assert_eq!(
                    (direct_scores.0.to_bits(), direct_scores.1.to_bits()),
                    reference_scores
                );
                assert_eq!(
                    (indexed_scores.0.to_bits(), indexed_scores.1.to_bits()),
                    reference_scores
                );
                rescued += usize::from(rescue);
                non_mega += usize::from(mega && !rescue);
                positive += usize::from(direct_scores.0 > 0.0);
            }
        }
        assert!(
            rescued >= 2 && non_mega > 100 && positive > 100,
            "{rescued} {non_mega} {positive}"
        );
    }

    #[test]
    fn indexed_top_k_keeps_the_replaced_ranking_and_tie_order() {
        let retriever = RustHybridCentroidRetriever::from_summaries(synthetic_summaries(), true)
            .expect("retriever");
        let members: HashMap<String, Vec<u32>> = retriever
            .summaries
            .iter()
            .map(|summary| (summary.component_key.clone(), Vec::new()))
            .collect();
        let mut ties = 0;
        // One cache across queries with varied middle initials (keys of the
        // summaries' middle-initial counters) exercises its lookups and evictions.
        let first_names = retriever.first_name_index();
        let mut middle_terms = MiddleTermCache::default();
        let mut rng = Lcg(31);
        for mut query in synthetic_queries().into_iter().cycle().take(60) {
            let mut hashes: Vec<u64> = (0..rng.below(3)).map(|_| rng.below(4)).collect();
            hashes.sort_unstable();
            hashes.dedup();
            query.middle_initial_hashes = hashes;
            let cached_terms =
                retriever.name_score_terms_cached(&query, &first_names, &mut middle_terms);
            assert_eq!(
                cached_terms
                    .iter()
                    .map(|term| term.to_bits())
                    .collect::<Vec<_>>(),
                retriever
                    .name_score_terms(&query)
                    .iter()
                    .map(|term| term.to_bits())
                    .collect::<Vec<_>>()
            );
        }
        for query in synthetic_queries() {
            let expected = reference_ranking(&retriever, &query);
            ties += expected
                .windows(2)
                .filter(|pair| pair[0].1 == pair[1].1)
                .count();
            for top_k in [1usize, 25, expected.len()] {
                let result = retriever
                    .build_pair_plan_query_result(
                        &query,
                        "anna",
                        0,
                        None,
                        &members,
                        top_k,
                        PlanScoring::Exact(None),
                    )
                    .expect("plan row");
                let bounds = retriever.specter_score_upper_bounds(std::slice::from_ref(&query));
                let name_terms = retriever.name_score_terms(&query);
                let indexed_terms =
                    retriever.name_score_terms_indexed(&query, &retriever.first_name_index());
                assert_eq!(
                    indexed_terms
                        .iter()
                        .map(|term| term.to_bits())
                        .collect::<Vec<_>>(),
                    name_terms
                        .iter()
                        .map(|term| term.to_bits())
                        .collect::<Vec<_>>()
                );
                let bounded = retriever
                    .build_pair_plan_query_result(
                        &query,
                        "anna",
                        0,
                        None,
                        &members,
                        top_k,
                        PlanScoring::Bounded {
                            specter_upper_bounds: &bounds[0],
                            name_terms: &name_terms,
                        },
                    )
                    .expect("bounded plan row");
                assert_eq!(bounded.row_component_keys, result.row_component_keys);
                assert_eq!(
                    bounded
                        .row_retrieval_scores
                        .iter()
                        .map(|score| score.to_bits())
                        .collect::<Vec<_>>(),
                    result
                        .row_retrieval_scores
                        .iter()
                        .map(|score| score.to_bits())
                        .collect::<Vec<_>>()
                );
                let observed: Vec<(String, u32)> = result
                    .row_component_keys
                    .into_iter()
                    .zip(
                        result
                            .row_retrieval_scores
                            .iter()
                            .map(|score| score.to_bits()),
                    )
                    .collect();
                assert_eq!(observed, expected[..top_k.min(expected.len())]);
            }
        }
        assert!(ties > 20, "{ties}");
    }

    #[test]
    fn specter_upper_bounds_cover_exact_scores_in_pairs_and_alone() {
        let retriever = RustHybridCentroidRetriever::from_summaries(synthetic_summaries(), true)
            .expect("retriever");
        let queries = synthetic_queries();
        let together = retriever.specter_score_upper_bounds(&queries);
        let exact = retriever.specter_score_rows(&queries);
        let mut checked = 0;
        for (query_index, query) in queries.iter().enumerate() {
            let alone = retriever.specter_score_upper_bounds(std::slice::from_ref(query));
            assert_eq!(
                alone[0]
                    .iter()
                    .map(|bound| bound.to_bits())
                    .collect::<Vec<_>>(),
                together[query_index]
                    .iter()
                    .map(|bound| bound.to_bits())
                    .collect::<Vec<_>>()
            );
            for (bound, score) in together[query_index].iter().zip(&exact[query_index]) {
                assert!(
                    f64::from(*bound) >= *score,
                    "bound {bound} below exact {score}"
                );
                checked += usize::from(*score > 0.0);
            }
        }
        assert!(checked > 100, "{checked}");
    }

    #[test]
    fn rescue_rule_thresholds() {
        assert!(rescues_mega_coauthors(200, 199, 0));
        assert!(!rescues_mega_coauthors(200, 198, 0));
        assert!(!rescues_mega_coauthors(2, 2, 0));
        assert!(rescues_mega_coauthors(3, 3, 0));
        assert!(!rescues_mega_coauthors(200, 199, 199));
    }

    #[test]
    fn counters_with_repeated_hashes_are_rejected() {
        let mut rng = Lcg(1);
        let mut bad = summary(&mut rng, "bad".to_string());
        bad.affiliation_counts = Some(CounterData::new(vec![(4, 1.0), (4, 2.0)], 3.0));
        assert!(RustHybridCentroidRetriever::from_summaries(vec![bad.clone()], true).is_err());
        assert!(RustHybridCentroidRetriever::from_summaries(vec![bad], false).is_ok());
    }

    /// The fused centroid and exemplar cosines must match the one-at-a-time path
    /// to rounding, and exactly for zero norms, length mismatches, and long
    /// exemplar lists (which keep the reference path).
    #[test]
    fn fused_specter_score_matches_reference_to_rounding() {
        let mut rng = Lcg(11);
        for case in 0..4000 {
            let mut summary = summary(&mut rng, format!("c{case}"));
            let mut query = query(&mut rng, Vec::new());
            // Half the cases use long vectors: several lane chunks plus a remainder.
            let length = [8usize, 13, 64, 768][if case % 2 == 0 {
                0
            } else {
                1 + rng.below(3) as usize
            }];
            let long_vector = |rng: &mut Lcg| -> Vec<f32> {
                (0..length)
                    .map(|_| rng.below(1000) as f32 / 500.0 - 1.0)
                    .collect()
            };
            if length != 8 {
                let values = long_vector(&mut rng);
                query.specter_norm = Some(vector_norm_f32(&values));
                query.specter = Some(std::sync::Arc::new(values.into()));
                if summary.specter_centroid.is_some() {
                    let centroid = long_vector(&mut rng);
                    summary.specter_centroid_norm = Some(vector_norm_f32(&centroid));
                    summary.specter_centroid = Some(centroid);
                }
            }
            let exemplar_count = rng.below(7) as usize;
            summary.exemplar_vectors = (0..exemplar_count).map(|_| long_vector(&mut rng)).collect();
            if rng.below(10) == 0 && exemplar_count > 0 {
                // A length mismatch must give the same NaN handling as the reference.
                summary.exemplar_vectors[0].push(0.5);
            }
            summary.exemplar_norms = summary
                .exemplar_vectors
                .iter()
                .map(|values| {
                    if rng.below(15) == 0 {
                        0.0
                    } else {
                        vector_norm_f32(values)
                    }
                })
                .collect();
            if rng.below(20) == 0 {
                query.specter_norm = query.specter_norm.map(|_| 0.0);
            }
            let reference = match (
                query.specter.as_ref(),
                query.specter_norm,
                summary.specter_centroid.as_ref(),
                summary.specter_centroid_norm,
            ) {
                (Some(q), Some(qn), Some(c), Some(cn)) => cosine_sim_with_norms(q, qn, c, cn),
                _ => 0.0,
            }
            .max(specter_exemplar_score(&query, &summary));
            let fused = fused_specter_score(&query, &summary);
            if reference.is_nan() || reference == 0.0 {
                assert_eq!(fused.to_bits(), reference.to_bits(), "case {case}");
            } else {
                let tolerance = 1e-12 * reference.abs().max(1e-3);
                assert!(
                    (fused - reference).abs() <= tolerance,
                    "case {case}: {fused} vs {reference}"
                );
            }
        }
    }

    /// Grouped scoring must equal the per-pair fused score bit for bit, with
    /// query groups of every size, mixed lengths, missing vectors, zero norms,
    /// and summaries past the fused kernel's five vectors.
    #[test]
    fn specter_score_rows_match_per_pair_scores() {
        let mut rng = Lcg(29);
        for round in 0..60 {
            let length = [8usize, 13, 64, 768][round % 4];
            let long_vector = |rng: &mut Lcg, length: usize| -> Vec<f32> {
                (0..length)
                    .map(|_| rng.below(1000) as f32 / 500.0 - 1.0)
                    .collect()
            };
            let mut summaries = Vec::new();
            for index in 0..20 {
                let mut summary = summary(&mut rng, format!("r{round}c{index}"));
                if summary.specter_centroid.is_some() {
                    let centroid = long_vector(&mut rng, length);
                    summary.specter_centroid_norm = Some(vector_norm_f32(&centroid));
                    summary.specter_centroid = Some(centroid);
                }
                let exemplar_count = rng.below(7) as usize;
                summary.exemplar_vectors = (0..exemplar_count)
                    .map(|_| long_vector(&mut rng, length))
                    .collect();
                if rng.below(10) == 0 && exemplar_count > 0 {
                    summary.exemplar_vectors[0].push(0.5);
                }
                summary.exemplar_norms = summary
                    .exemplar_vectors
                    .iter()
                    .map(|values| {
                        if rng.below(15) == 0 {
                            0.0
                        } else {
                            vector_norm_f32(values)
                        }
                    })
                    .collect();
                summaries.push(summary);
            }
            let retriever = RustHybridCentroidRetriever::from_summaries(summaries, true)
                .expect("valid summaries");
            let query_count = 1 + rng.below(11) as usize;
            let queries: Vec<RetrievalQueryData> = (0..query_count)
                .map(|_| {
                    let mut query = query(&mut rng, Vec::new());
                    match rng.below(6) {
                        0 => {
                            query.specter = None;
                            query.specter_norm = None;
                        }
                        1 => {
                            let values = long_vector(&mut rng, length + 1);
                            query.specter_norm = Some(vector_norm_f32(&values));
                            query.specter = Some(std::sync::Arc::new(values.into()));
                        }
                        _ => {
                            let values = long_vector(&mut rng, length);
                            query.specter_norm = Some(if rng.below(20) == 0 {
                                0.0
                            } else {
                                vector_norm_f32(&values)
                            });
                            query.specter = Some(std::sync::Arc::new(values.into()));
                        }
                    }
                    query
                })
                .collect();
            let rows = retriever.specter_score_rows(&queries);
            for (query_index, query) in queries.iter().enumerate() {
                for (summary_index, summary) in retriever.summaries.iter().enumerate() {
                    assert_eq!(
                        rows[query_index][summary_index].to_bits(),
                        fused_specter_score(query, summary).to_bits(),
                        "round {round} query {query_index} summary {summary_index}"
                    );
                }
            }
        }
    }

    /// The AVX2 kernel must equal the portable one bit for bit, so scores do not
    /// depend on the CPU.
    #[test]
    fn vector_group_dots_match_fused_dot_products_bits() {
        let mut rng = Lcg(77);
        for len in [0usize, 1, 7, 8, 9, 64, 767, 768, 769] {
            let make = |rng: &mut Lcg| -> Vec<f64> {
                (0..len)
                    .map(|_| f64::from(rng.below(1000) as f32 / 500.0 - 1.0))
                    .collect()
            };
            let query = make(&mut rng);
            let vectors: Vec<Vec<f64>> = (0..5).map(|_| make(&mut rng)).collect();
            for count in 0..=5 {
                let slices: Vec<&[f64]> = vectors[..count].iter().map(Vec::as_slice).collect();
                let observed = vector_group_dot_products(&query, &slices);
                for (position, vector) in slices.iter().enumerate() {
                    // The f32 kernel widens the same values in its loop.
                    let query_f32: Vec<f32> = query.iter().map(|value| *value as f32).collect();
                    let vector_f32: Vec<f32> = vector.iter().map(|value| *value as f32).collect();
                    let expected = fused_dot_products::<1>(&query_f32, [&vector_f32])[0];
                    let portable = grouped_dots_portable::<1>([&query], vector)[0];
                    assert_eq!(
                        observed[position].to_bits(),
                        expected.to_bits(),
                        "len={len} count={count}"
                    );
                    assert_eq!(
                        portable.to_bits(),
                        expected.to_bits(),
                        "len={len} count={count}"
                    );
                }
            }
        }
    }

    #[test]
    fn avx2_dot_products_match_portable_bits() {
        #[cfg(target_arch = "x86_64")]
        {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return;
            }
            let mut rng = Lcg(23);
            for case in 0..500 {
                let length = [1usize, 7, 8, 9, 64, 767, 768, 1031][case % 8];
                let random = |rng: &mut Lcg| -> Vec<f32> {
                    (0..length)
                        .map(|_| rng.below(20001) as f32 / 1000.0 - 10.0)
                        .collect()
                };
                let query = random(&mut rng);
                let vectors: Vec<Vec<f32>> = (0..5).map(|_| random(&mut rng)).collect();
                let slices = [
                    vectors[0].as_slice(),
                    vectors[1].as_slice(),
                    vectors[2].as_slice(),
                    vectors[3].as_slice(),
                    vectors[4].as_slice(),
                ];
                let portable = lane_dot_products(&query, slices);
                // SAFETY: AVX2 was detected above.
                let avx2 = unsafe { fused_dot_products_avx2(&query, slices) };
                for k in 0..5 {
                    assert_eq!(
                        portable[k].to_bits(),
                        avx2[k].to_bits(),
                        "case {case} vector {k}"
                    );
                }
            }
        }
    }

    /// Lane-summed SPECTER scoring versus the sequential reference, 768-dim vectors.
    /// Run with `--ignored --nocapture` in a release build.
    #[test]
    #[ignore = "benchmark"]
    fn fused_specter_score_timing() {
        let mut rng = Lcg(5);
        let dim = 768;
        let random_vector = |rng: &mut Lcg| -> Vec<f32> {
            (0..dim)
                .map(|_| rng.below(2001) as f32 / 1000.0 - 1.0)
                .collect()
        };
        let query_vector = random_vector(&mut rng);
        let query = RetrievalQueryData {
            specter_norm: Some(vector_norm_f32(&query_vector)),
            specter: Some(std::sync::Arc::new(query_vector.into())),
            ..query(&mut rng, Vec::new())
        };
        let component_count: usize = std::env::var("BENCH_COMPONENTS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(2000);
        let summaries: Vec<RetrievalSummaryData> = (0..component_count)
            .map(|index| {
                let mut summary = summary(&mut rng, format!("c{index}"));
                let centroid = random_vector(&mut rng);
                summary.specter_centroid_norm = Some(vector_norm_f32(&centroid));
                summary.specter_centroid = Some(centroid);
                summary.exemplar_vectors = (0..4).map(|_| random_vector(&mut rng)).collect();
                summary.exemplar_norms = summary
                    .exemplar_vectors
                    .iter()
                    .map(|values| vector_norm_f32(values))
                    .collect();
                summary
            })
            .collect();
        let reference = |summary: &RetrievalSummaryData| -> f64 {
            cosine_sim_with_norms(
                query.specter.as_ref().unwrap(),
                query.specter_norm.unwrap(),
                summary.specter_centroid.as_ref().unwrap(),
                summary.specter_centroid_norm.unwrap(),
            )
            .max(specter_exemplar_score(&query, summary))
        };
        for (label, fast) in [
            ("reference", false),
            ("lanes", true),
            ("reference", false),
            ("lanes", true),
        ] {
            let start = std::time::Instant::now();
            let mut total = 0.0;
            let repeats = 40_000 / summaries.len();
            for _ in 0..repeats {
                for summary in &summaries {
                    total += if fast {
                        fused_specter_score(&query, summary)
                    } else {
                        reference(summary)
                    };
                }
            }
            let per_score =
                start.elapsed().as_secs_f64() * 1e9 / ((repeats * summaries.len()) as f64);
            println!("{label}: {per_score:.0} ns per score (checksum {total:.6})");
        }
    }

    /// The two-pass plan's top k of every query, as `plan()` computes it,
    /// and how many candidates waited for a tight bound.
    fn two_pass_rankings(
        retriever: &RustHybridCentroidRetriever,
        queries: &[RetrievalQueryData],
        top_k: usize,
    ) -> (Vec<Vec<(usize, f32)>>, usize) {
        let centroid_bounds = retriever.specter_centroid_bounds(queries);
        let first_names = retriever.first_name_index();
        let first_passes: Vec<Option<PlanFirstPass>> = queries
            .iter()
            .zip(&centroid_bounds)
            .map(|(query, bounds)| {
                let (selection, top_k) = retriever.plan_query_candidates(query, None, top_k)?;
                let terms = retriever.name_score_terms_indexed(query, &first_names);
                Some(if selection.return_all {
                    PlanFirstPass::Done(retriever.plan_score_all(query, &selection.indices, top_k))
                } else {
                    retriever.plan_first_pass(query, &selection.indices, top_k, bounds, &terms)
                })
            })
            .collect();
        let pending: Vec<Option<&PendingPlanQuery>> = first_passes
            .iter()
            .map(|pass| match pass {
                Some(PlanFirstPass::Pending(pending)) => Some(pending),
                _ => None,
            })
            .collect();
        let waiting = pending
            .iter()
            .flatten()
            .map(|pending| bounded::survivor_indices_for_tests(pending).len())
            .sum();
        let tight = retriever.specter_survivor_bounds(queries, &pending, &centroid_bounds);
        drop(pending);
        let rankings = first_passes
            .into_iter()
            .zip(queries)
            .zip(&tight)
            .map(|((pass, query), tight)| match pass {
                None => Vec::new(),
                Some(PlanFirstPass::Done(scored)) => scored,
                Some(PlanFirstPass::Pending(pending)) => {
                    retriever.plan_finish(query, pending, tight)
                }
            })
            .collect();
        (rankings, waiting)
    }

    fn exact_rankings(
        retriever: &RustHybridCentroidRetriever,
        queries: &[RetrievalQueryData],
        top_k: usize,
    ) -> Vec<Vec<(usize, f32)>> {
        queries
            .iter()
            .map(
                |query| match retriever.plan_query_candidates(query, None, top_k) {
                    None => Vec::new(),
                    Some((selection, top_k)) => {
                        retriever.plan_score_all(query, &selection.indices, top_k)
                    }
                },
            )
            .collect()
    }

    fn ranking_bits(ranking: &[(usize, f32)]) -> Vec<(usize, u32)> {
        ranking
            .iter()
            .map(|(index, score)| (*index, score.to_bits()))
            .collect()
    }

    /// A unit-scale vector near `base`: `spread` sets how far it strays.
    fn near(base: &[f32], spread: f32, rng: &mut Lcg) -> Vec<f32> {
        base.iter()
            .map(|value| value + spread * (rng.below(1000) as f32 / 500.0 - 1.0))
            .collect()
    }

    /// Summaries whose exemplars sit near their centroid, as an author's papers
    /// do, so loose bounds prune; then the cases a ball bound must not cover.
    fn clustered_summaries(rng: &mut Lcg, bases: &[Vec<f32>]) -> Vec<RetrievalSummaryData> {
        let mut summaries: Vec<RetrievalSummaryData> = bases
            .iter()
            .enumerate()
            .map(|(index, base)| {
                let mut summary = summary(rng, format!("k{index:03}"));
                let exemplars: Vec<Vec<f32>> = (0..1 + rng.below(4))
                    .map(|_| near(base, 0.15, rng))
                    .collect();
                let centroid: Vec<f32> = (0..base.len())
                    .map(|dim| {
                        exemplars.iter().map(|v| v[dim]).sum::<f32>() / exemplars.len() as f32
                    })
                    .collect();
                summary.specter_centroid_norm = Some(vector_norm_f32(&centroid));
                summary.specter_centroid = Some(centroid);
                summary.exemplar_norms = exemplars.iter().map(|v| vector_norm_f32(v)).collect();
                summary.exemplar_vectors = exemplars;
                summary
            })
            .collect();
        let base = &bases[0];
        // Five exemplars plus a centroid: more vectors than the fused kernel holds.
        let mut crowded = summaries[0].clone();
        crowded.component_key = "edge_crowded".to_string();
        crowded.exemplar_vectors = (0..5).map(|_| near(base, 0.1, rng)).collect();
        crowded.exemplar_norms = crowded
            .exemplar_vectors
            .iter()
            .map(|v| vector_norm_f32(v))
            .collect();
        // A zero exemplar, whose cosine is 0.0.
        let mut zero = summaries[1].clone();
        zero.component_key = "edge_zero".to_string();
        zero.exemplar_vectors.push(vec![0.0; base.len()]);
        zero.exemplar_norms.push(0.0);
        // A stored norm far below its vector's: cosines above 1.0, no ball.
        let mut short_norm = summaries[2].clone();
        short_norm.component_key = "edge_short_norm".to_string();
        short_norm.exemplar_norms[0] *= 0.25;
        // A centroid of another length than the queries.
        let mut other_length = summaries[3].clone();
        other_length.component_key = "edge_other_length".to_string();
        other_length.specter_centroid = Some(vec![0.5; 4]);
        other_length.specter_centroid_norm = Some(1.0);
        // No centroid, exemplars only.
        let mut no_centroid = summaries[4].clone();
        no_centroid.component_key = "edge_no_centroid".to_string();
        no_centroid.specter_centroid = None;
        no_centroid.specter_centroid_norm = None;
        summaries.extend([crowded, zero, short_norm, other_length, no_centroid]);
        summaries
    }

    #[test]
    fn two_pass_plan_matches_exact_ranking_and_bounds_cover_exact_scores() {
        let mut rng = Lcg(97);
        let bases: Vec<Vec<f32>> = (0..120)
            .map(|_| {
                (0..24)
                    .map(|_| rng.below(1000) as f32 / 500.0 - 1.0)
                    .collect()
            })
            .collect();
        let clustered = RustHybridCentroidRetriever::from_summaries(
            clustered_summaries(&mut rng, &bases),
            true,
        )
        .expect("clustered retriever");
        let mut queries: Vec<RetrievalQueryData> = (0..60)
            .map(|index| {
                let mut query = query(&mut rng, Vec::new());
                let values = near(&bases[index % bases.len()], 0.3, &mut rng);
                query.specter_norm = Some(vector_norm_f32(&values));
                query.specter = Some(Arc::new(values.into()));
                query
            })
            .collect();
        // A zero vector, no vector, a wrong stored norm, and another length.
        let mut zero = queries[0].clone();
        zero.specter = Some(Arc::new(vec![0.0f32; 24].into()));
        zero.specter_norm = Some(0.0);
        let mut missing = queries[1].clone();
        missing.specter = None;
        missing.specter_norm = None;
        let mut short_norm = queries[2].clone();
        short_norm.specter_norm = short_norm.specter_norm.map(|norm| norm * 0.5);
        let mut other_length = queries[3].clone();
        other_length.specter = Some(Arc::new(vec![0.5f32; 4].into()));
        other_length.specter_norm = Some(1.0);
        queries.extend([zero, missing, short_norm, other_length]);

        let random = RustHybridCentroidRetriever::from_summaries(synthetic_summaries(), true)
            .expect("random retriever");
        let random_queries = synthetic_queries();
        let mut clustered_waiting = 0;
        let mut clustered_candidates = 0;
        for (retriever, queries) in [(&clustered, &queries), (&random, &random_queries)] {
            for top_k in [1usize, 5, 25] {
                let (rankings, waiting) = two_pass_rankings(retriever, queries, top_k);
                let expected = exact_rankings(retriever, queries, top_k);
                for (query_index, (ranking, expected)) in rankings.iter().zip(&expected).enumerate()
                {
                    assert_eq!(
                        ranking_bits(ranking),
                        ranking_bits(expected),
                        "query {query_index} top_k {top_k}"
                    );
                }
                if std::ptr::eq(retriever, &clustered) {
                    clustered_waiting += waiting;
                    clustered_candidates += queries.len() * retriever.summaries.len();
                }
            }
            // Every bound covers the exact SPECTER score.
            let centroid_bounds = retriever.specter_centroid_bounds(queries);
            for (query, bounds) in queries.iter().zip(&centroid_bounds) {
                for (index, summary) in retriever.summaries.iter().enumerate() {
                    let exact = fused_specter_score(query, summary);
                    if bounds[index].is_finite() {
                        let ball = retriever.specter_balls[index].expect("ball");
                        assert!(
                            bounded::ball_bound_for_tests(bounds[index], ball) >= exact,
                            "ball bound below exact {exact} for {}",
                            summary.component_key
                        );
                    }
                }
            }
        }
        // The clustered fixture prunes: far fewer candidates wait than exist.
        assert!(
            clustered_waiting * 4 < clustered_candidates,
            "{clustered_waiting} of {clustered_candidates}"
        );
        // The edge summaries have no ball; the short stored norm query and the
        // other-length query get no finite centroid bound.
        let balls: Vec<bool> = clustered
            .specter_balls
            .iter()
            .map(Option::is_some)
            .collect();
        assert!(balls[..120].iter().all(|has| *has));
        assert_eq!(&balls[120..], &[false, true, false, false, false]);
        let centroid_bounds = clustered.specter_centroid_bounds(&queries);
        assert!(centroid_bounds[62].iter().all(|bound| bound.is_nan()));
        assert!(centroid_bounds[63].iter().all(|bound| bound.is_nan()));
        assert!(centroid_bounds[60][..120].iter().all(|bound| *bound == 0.0));
    }

    #[test]
    fn extreme_specter_magnitudes_fall_back_to_exact_bounds() {
        let mut rng = Lcg(103);
        for scale in [1e-26_f32, 1e30_f32] {
            let values = vec![scale; 17];
            let norm = vector_norm_f32(&values);
            let (mut summary, mut query) = (
                summary(&mut rng, "component".to_owned()),
                query(&mut rng, Vec::new()),
            );
            summary.specter_centroid = Some(values.clone());
            summary.specter_centroid_norm = Some(norm);
            summary.exemplar_vectors.clear();
            summary.exemplar_norms.clear();
            query.specter = Some(Arc::new(values.into()));
            query.specter_norm = Some(norm);
            let retriever = RustHybridCentroidRetriever::from_summaries(vec![summary], true)
                .expect("retriever");
            let queries = [query];
            let centroid = retriever.specter_centroid_bounds(&queries);
            assert_eq!(centroid[0][0], f32::INFINITY);
            let pending = bounded::pending_for_tests(vec![0]);
            let tight = retriever.specter_survivor_bounds(&queries, &[Some(&pending)], &centroid);
            let exact = fused_specter_score(&queries[0], &retriever.summaries[0]);
            assert!(exact > 0.99);
            assert_eq!(tight[0][0], f32_at_or_above(exact));
        }
    }

    #[test]
    fn chooser_specter_scores_match_sequential_cosines_bit_for_bit() {
        let mut rng = Lcg(211);
        let mut summaries = synthetic_summaries();
        let base = summaries[0].clone();
        let lengths = [16usize, 15];
        for (index, exemplar_count) in [0usize, 1, 4, 5, 6, 9].into_iter().enumerate() {
            let mut crowded = base.clone();
            crowded.component_key = format!("crowded{index}");
            crowded.exemplar_vectors = (0..exemplar_count)
                .map(|slot| {
                    let len = lengths[usize::from(slot % 3 == 2)];
                    (0..len)
                        .map(|_| rng.below(1000) as f32 / 500.0 - 1.0)
                        .collect()
                })
                .collect();
            crowded.exemplar_norms = crowded
                .exemplar_vectors
                .iter()
                .map(|values| vector_norm_f32(values))
                .collect();
            if exemplar_count > 1 {
                // A zero norm scores 0.0 and a NaN norm stays NaN.
                crowded.exemplar_norms[1] = 0.0;
            }
            if exemplar_count > 3 {
                crowded.exemplar_norms[3] = f64::NAN;
            }
            if index % 2 == 1 {
                crowded.specter_centroid = None;
            }
            summaries.push(crowded);
        }
        let mut queries = synthetic_queries();
        let mut zero = queries[0].clone();
        zero.specter = Some(Arc::new(vec![0.0f32; 16].into()));
        zero.specter_norm = Some(0.0);
        queries.push(zero);
        // A cosine is defined only for present, nonzero, finite vectors of one length.
        let defined = |q: &[f32], qn: f64, v: &[f32], n: f64| -> Option<f64> {
            if qn == 0.0 || !qn.is_finite() || n == 0.0 || v.len() != q.len() {
                return None;
            }
            let cosine = cosine_sim_with_norms(q, qn, v, n);
            (!cosine.is_nan()).then_some(cosine)
        };
        let same = |left: f32, right: f32| {
            (left.is_nan() && right.is_nan()) || left.to_bits() == right.to_bits()
        };
        let mut missing_exemplar_scores = 0;
        for query in &queries {
            for summary in &summaries {
                let (reference_centroid, reference_exemplar) =
                    match (query.specter.as_ref(), query.specter_norm) {
                        (Some(q), Some(qn)) => {
                            let centroid = match (
                                summary.specter_centroid.as_ref(),
                                summary.specter_centroid_norm,
                            ) {
                                (Some(c), Some(cn)) => defined(q, qn, c, cn),
                                _ => None,
                            };
                            let exemplars: Vec<f64> = summary
                                .exemplar_vectors
                                .iter()
                                .zip(summary.exemplar_norms.iter())
                                .filter_map(|(v, n)| defined(q, qn, v, *n))
                                .collect();
                            (
                                centroid.map_or(f32::NAN, |value| value as f32),
                                if exemplars.is_empty() {
                                    f32::NAN
                                } else {
                                    exemplars.into_iter().fold(0.0f64, f64::max) as f32
                                },
                            )
                        }
                        _ => (f32::NAN, f32::NAN),
                    };
                let (centroid, exemplar) = chooser_specter_scores(query, summary);
                assert!(same(centroid, reference_centroid));
                assert!(same(exemplar, reference_exemplar));
                missing_exemplar_scores += usize::from(exemplar.is_nan());
            }
        }
        // The zero-vector query and the exemplar-free summaries exercise the missing case.
        assert!(missing_exemplar_scores > 0);
    }

    #[test]
    fn reused_overlap_buffers_match_fresh_ones() {
        let retriever = RustHybridCentroidRetriever::from_summaries(synthetic_summaries(), true)
            .expect("retriever");
        let index = retriever.overlap_index();
        let count = retriever.summaries.len();
        // Twice over, so each query starts from a buffer other queries used.
        for query in synthetic_queries().iter().chain(&synthetic_queries()) {
            let prepared = retriever.prepare_query(query);
            let fresh: Vec<_> = index
                .component_overlaps(query, &prepared, count)
                .iter()
                .map(ComponentOverlap::bits)
                .collect();
            let reused: Vec<_> = index.with_component_overlaps(query, &prepared, count, |all| {
                all.iter().map(ComponentOverlap::bits).collect()
            });
            assert_eq!(fresh, reused);
        }
    }

    #[test]
    fn fused_middle_and_year_filters_match_sequential_filters() {
        let mut rng = Lcg(223);
        let mut summaries = synthetic_summaries();
        for summary in summaries.iter_mut() {
            summary.middle_initial_counts = match rng.below(3) {
                0 => None,
                _ => counter(vec![(rng.below(4), 1.0)]),
            };
            if rng.below(4) != 0 {
                let start = 1950 + rng.below(70) as i64;
                summary.year_min = Some(start);
                summary.year_max = Some(start + rng.below(30) as i64);
            }
        }
        let retriever =
            RustHybridCentroidRetriever::from_summaries(summaries, true).expect("retriever");
        let reference = |query: &RetrievalQueryData, mut indices: Vec<usize>| -> Vec<usize> {
            let middle: Vec<usize> = indices
                .iter()
                .copied()
                .filter(|idx| {
                    !has_middle_initial_conflict(
                        &query.middle_initial_hashes,
                        &retriever.summaries[*idx].middle_initial_counts,
                    )
                })
                .collect();
            if !middle.is_empty() {
                indices = middle;
            }
            let year: Vec<usize> = indices
                .iter()
                .copied()
                .filter(|idx| {
                    !has_impossible_year_conflict(
                        query.year,
                        &retriever.summaries[*idx],
                        RETRIEVAL_HARD_FILTER_MAX_YEAR_GAP,
                    )
                })
                .collect();
            if !year.is_empty() {
                indices = year;
            }
            indices
        };
        let count = retriever.summaries.len();
        for (number, query) in synthetic_queries().iter().enumerate() {
            for (middle, year) in [
                (vec![], None),
                (vec![1u64], None),
                (vec![], Some(1940i64)),
                (vec![2, 3], Some(1990)),
                (vec![99], Some(2100)),
                (vec![99], Some(1800)),
            ] {
                let mut query = query.clone();
                query.middle_initial_hashes = middle;
                query.year = year;
                // Candidate sets: all, every third, and one summary.
                for indices in [
                    (0..count).collect::<Vec<_>>(),
                    (0..count).filter(|idx| (idx + number) % 3 == 0).collect(),
                    vec![number % count],
                ] {
                    let fused = retriever
                        .hard_filtered_candidate_indices_for_query(&query, indices.clone());
                    assert!(!fused.return_all);
                    assert_eq!(fused.indices, reference(&query, indices));
                }
            }
        }
    }

    #[test]
    fn survivor_bounds_cover_exact_scores() {
        let mut rng = Lcg(101);
        let bases: Vec<Vec<f32>> = (0..40)
            .map(|_| {
                (0..16)
                    .map(|_| rng.below(1000) as f32 / 500.0 - 1.0)
                    .collect()
            })
            .collect();
        let retriever = RustHybridCentroidRetriever::from_summaries(
            clustered_summaries(&mut rng, &bases),
            true,
        )
        .expect("retriever");
        let queries: Vec<RetrievalQueryData> = (0..9)
            .map(|index| {
                let mut query = query(&mut rng, Vec::new());
                let values = near(&bases[index], 0.4, &mut rng);
                query.specter_norm = Some(vector_norm_f32(&values));
                query.specter = Some(Arc::new(values.into()));
                query
            })
            .collect();
        let centroid_bounds = retriever.specter_centroid_bounds(&queries);
        // Every summary waits for every query, odd and even counts per summary.
        let all: Vec<PendingPlanQuery> = queries
            .iter()
            .enumerate()
            .map(|(index, _)| {
                bounded::pending_for_tests(
                    (0..retriever.summaries.len() as u32)
                        .filter(|summary| !(*summary as usize + index).is_multiple_of(3))
                        .collect(),
                )
            })
            .collect();
        let pending: Vec<Option<&PendingPlanQuery>> = all.iter().map(Some).collect();
        let tight = retriever.specter_survivor_bounds(&queries, &pending, &centroid_bounds);
        let reference = retriever.specter_score_upper_bounds(&queries);
        for (query_index, (query, waiting)) in queries.iter().zip(&all).enumerate() {
            for (position, summary_index) in bounded::survivor_indices_for_tests(waiting)
                .iter()
                .enumerate()
            {
                let summary = &retriever.summaries[*summary_index];
                let bound = tight[query_index][position];
                let exact = fused_specter_score(query, summary);
                assert!(
                    f64::from(bound) >= exact,
                    "tight {bound} below exact {exact}"
                );
                // Where the full bound is finite, the tight bound is no looser.
                let full = reference[query_index][*summary_index];
                assert!(
                    bound <= full || !full.is_finite(),
                    "tight {bound} above full {full}"
                );
            }
        }
    }
}
