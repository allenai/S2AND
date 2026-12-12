//! Coauthor pair features computed from per-paper author aggregates.
//!
//! A signature's coauthors are its paper's authors at every other position.
//! Three pair features compare two signatures' coauthors: the Jaccard of their
//! name sets (`coauthor_match`), of their name blocks (`coauthor_overlap`), and
//! a Jaccard of the character 2-4-gram counts of their names, with the
//! denominator capped at 5000 (`coauthor_similarity`).
//!
//! Materializing those per signature costs O(authors) allocations per signature
//! and O(authors^2) per paper, and INSPIRE papers have up to ~3,200 authors.
//! Instead each paper stores its whole author list once: sorted interned name
//! ids, sorted interned block ids and summed gram counts. Each signature stores
//! only its own author's name and which of its name and block no other author
//! shares. A pair's features subtract each side's own author from its paper's
//! aggregates. The results are exact: names and blocks are interned by string
//! equality, gram keys are injective, and every count is an integer summed
//! without rounding.

use crate::HashMap;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::text_compat::{compute_block_compat, normalize_text_compat_native};
use crate::PaperId;

/// Denominator cap of the coauthor-similarity Jaccard (Python `counter_jaccard(..., denominator_max=5000)`).
const GRAM_SIMILARITY_DENOMINATOR_MAX_COUNT: u64 = 5000;
const GRAM_SIMILARITY_DENOMINATOR_MAX: f64 = GRAM_SIMILARITY_DENOMINATOR_MAX_COUNT as f64;

/// Largest accepted coauthor n-gram total for one paper.
/// The check keeps the stored `u32` total from truncation. The value keeps the
/// input range of the former f32 counters; counts are now integers and
/// similarities use f64.
const MAX_PAPER_GRAM_TOTAL: u64 = 1 << 24;

/// One paper's authors, aggregated once for every signature on it.
#[derive(Clone, Default)]
pub(crate) struct PaperCoauthors {
    /// Sorted distinct interned author names.
    names: Vec<u32>,
    /// Sorted distinct interned name blocks (`compute_block_compat` of each name).
    blocks: Vec<u32>,
    /// Character 2-4-gram counts summed over all author names, sorted by gram
    /// key. Empty when n-gram features are not preprocessed.
    grams: Vec<(u32, u32)>,
    gram_total: u32,
    /// Counts at the most frequent ranks, zero for absent grams.
    dense_prefix: Option<Box<[u16; DENSE_PREFIX_LEN]>>,
}

/// A signature's own author on its paper, which its coauthors exclude.
#[derive(Clone, Copy, Default)]
pub(crate) struct SignatureCoauthors {
    /// Own author's name id; `None` when the paper lists no author at the
    /// signature's position.
    own_name: Option<u32>,
    /// Own name id when no other author on the paper has that name.
    removed_name: Option<u32>,
    /// Own block id when no other author on the paper has that block.
    removed_block: Option<u32>,
}

/// Character 2-4-gram counts of each interned author name, sorted by key.
/// Any fixed bijection of grams gives the same sums of minimums. With many
/// big papers, keys are frequency ranks, so `removed_gram_jaccard` reaches its
/// cap after few entries; otherwise they stay `gram_key`s.
#[derive(Default)]
pub(crate) struct NameGrams {
    offsets: Vec<u32>,
    entries: Vec<(u32, u32)>,
    /// Distinct grams over the names when keys are frequency ranks, which are
    /// then `0..ranked`. `None` when keys are `gram_key`s.
    ranked: Option<usize>,
}

impl NameGrams {
    fn empty(name_count: usize) -> Self {
        Self {
            offsets: vec![0; name_count + 1],
            entries: Vec::new(),
            ranked: None,
        }
    }

    /// `papers` holds each paper's interned author names.
    fn build(
        names: &[&str],
        papers: &[(&PaperId, Vec<(i64, u32)>)],
        parallel: bool,
    ) -> PyResult<Self> {
        let mut per_name = if parallel {
            names
                .par_iter()
                .with_min_len(MIN_ITEMS_PER_TASK)
                .map(|name| name_grams(name))
                .collect::<PyResult<Vec<_>>>()?
        } else {
            names
                .iter()
                .map(|name| name_grams(name))
                .collect::<PyResult<Vec<_>>>()?
        };
        // Frequency ranks shorten only the merges of papers big enough to reach
        // the similarity cap. Ranking costs about as much as a build's other
        // coauthor work, so builds with few such papers skip it.
        let is_big = |(_, authors): &(&PaperId, Vec<(i64, u32)>)| {
            authors
                .iter()
                .map(|(_, name)| per_name[*name as usize].len())
                .sum::<usize>()
                >= DENSE_GRAM_SUM_MIN_OCCURRENCES
        };
        let big_papers = if parallel {
            papers
                .par_iter()
                .with_min_len(4)
                .map(is_big)
                .filter(|big| *big)
                .count()
        } else {
            papers.iter().map(is_big).filter(|big| *big).count()
        };
        let ranked = if big_papers >= RANKED_GRAMS_MIN_BIG_PAPERS {
            let (ranks, ranked) = gram_ranks(&per_name, parallel);
            let remap = |grams: &mut Vec<(u32, u32)>| {
                for (key, _) in grams.iter_mut() {
                    *key = ranks[gram_index(*key)];
                }
                grams.sort_unstable_by_key(|(key, _)| *key);
            };
            if parallel {
                per_name
                    .par_iter_mut()
                    .with_min_len(MIN_ITEMS_PER_TASK)
                    .for_each(remap);
            } else {
                per_name.iter_mut().for_each(remap);
            }
            Some(ranked)
        } else {
            None
        };
        let mut offsets = Vec::with_capacity(per_name.len() + 1);
        offsets.push(0u32);
        let mut entries = Vec::with_capacity(per_name.iter().map(Vec::len).sum());
        for grams in per_name {
            entries.extend(grams);
            offsets.push(u32::try_from(entries.len()).map_err(|_| {
                pyo3::exceptions::PyValueError::new_err("coauthor n-gram table exceeds u32 offsets")
            })?);
        }
        Ok(Self {
            offsets,
            entries,
            ranked,
        })
    }

    fn of(&self, name: Option<u32>) -> &[(u32, u32)] {
        match name {
            Some(name) => {
                let name = name as usize;
                &self.entries[self.offsets[name] as usize..self.offsets[name + 1] as usize]
            }
            None => &[],
        }
    }
}

/// Key of a gram of 2-4 lowercase ASCII letters: its bytes, big-endian.
///
/// Injective because letters are nonzero bytes, so the key's highest nonzero
/// byte fixes the gram's length.
fn gram_key(gram: &[u8]) -> u32 {
    gram.iter()
        .fold(0u32, |key, byte| (key << 8) | u32::from(*byte))
}

/// Number of grams of 2-4 lowercase ASCII letters.
const GRAM_SPACE: usize = 26 * 26 + 26 * 26 * 26 + 26 * 26 * 26 * 26;

/// Dense index of a `gram_key`: grams of each width in base-26 order,
/// shorter widths first.
fn gram_index(key: u32) -> usize {
    // Letters are nonzero bytes, so the highest nonzero byte fixes the width.
    let width = 4 - (key.leading_zeros() / 8) as usize;
    let offset = match width {
        2 => 0,
        3 => 26 * 26,
        _ => 26 * 26 + 26 * 26 * 26,
    };
    let digits = (0..width).rev().fold(0usize, |index, byte| {
        index * 26 + ((key >> (8 * byte)) & 0xff) as usize - usize::from(b'a')
    });
    offset + digits
}

/// Rank of every gram index that the names contain: grams by decreasing
/// total count over the names, ties by index. Only those entries are read.
/// Also returns how many grams the names contain.
fn gram_ranks(per_name: &[Vec<(u32, u32)>], parallel: bool) -> (Vec<u32>, usize) {
    let entries: usize = per_name.iter().map(Vec::len).sum();
    if entries < GRAM_SPACE {
        sparse_gram_ranks(per_name)
    } else {
        dense_gram_ranks(per_name, entries, parallel)
    }
}

/// `gram_ranks` from dense count tables over every gram.
fn dense_gram_ranks(
    per_name: &[Vec<(u32, u32)>],
    entries: usize,
    parallel: bool,
) -> (Vec<u32>, usize) {
    let count_grams = |names: &[Vec<(u32, u32)>]| {
        let mut totals = vec![0u64; GRAM_SPACE];
        for (key, count) in names.iter().flatten() {
            totals[gram_index(*key)] += u64::from(*count);
        }
        totals
    };
    let totals = if parallel {
        // Limit the number of dense tables to keep allocation costs low.
        let tables = (entries / GRAM_RANK_ENTRIES_PER_TABLE).clamp(1, rayon::current_num_threads());
        let chunk = per_name.len().div_ceil(tables).max(1);
        let partial: Vec<_> = per_name.par_chunks(chunk).map(count_grams).collect();
        let mut totals = vec![0u64; GRAM_SPACE];
        for table in partial {
            for (total, other) in totals.iter_mut().zip(table) {
                *total += other;
            }
        }
        totals
    } else {
        count_grams(per_name)
    };
    // Grams that occur, by decreasing total then index, then the rest by
    // index: the order a sort of every gram by (decreasing total, index) gives.
    let mut occurring: Vec<u32> = (0..GRAM_SPACE as u32)
        .filter(|index| totals[*index as usize] > 0)
        .collect();
    let sort_key = |index: &u32| (std::cmp::Reverse(totals[*index as usize]), *index);
    if parallel {
        occurring.par_sort_unstable_by_key(sort_key);
    } else {
        occurring.sort_unstable_by_key(sort_key);
    }
    let ranked = occurring.len();
    let mut ranks = vec![0u32; GRAM_SPACE];
    let mut next = 0u32;
    for index in occurring {
        ranks[index as usize] = next;
        next += 1;
    }
    for (index, total) in totals.iter().enumerate() {
        if *total == 0 {
            ranks[index] = next;
            next += 1;
        }
    }
    (ranks, ranked)
}

/// `gram_ranks` for fewer entries than grams: sorting the entries is cheaper
/// than scanning dense tables over every gram, and gives the same ranks.
fn sparse_gram_ranks(per_name: &[Vec<(u32, u32)>]) -> (Vec<u32>, usize) {
    let mut counts: Vec<(u32, u64)> = per_name
        .iter()
        .flatten()
        .map(|(key, count)| (gram_index(*key) as u32, u64::from(*count)))
        .collect();
    counts.sort_unstable_by_key(|(index, _)| *index);
    let mut totals: Vec<(u32, u64)> = Vec::with_capacity(counts.len());
    for (index, count) in counts {
        match totals.last_mut() {
            Some((last, total)) if *last == index => *total += count,
            _ => totals.push((index, count)),
        }
    }
    totals.sort_unstable_by_key(|(index, total)| (std::cmp::Reverse(*total), *index));
    let ranked = totals.len();
    let mut ranks = vec![0u32; GRAM_SPACE];
    for (rank, (index, _)) in totals.into_iter().enumerate() {
        ranks[index as usize] = rank as u32;
    }
    (ranks, ranked)
}

/// Gram entries per dense count table in `gram_ranks`.
const GRAM_RANK_ENTRIES_PER_TABLE: usize = 1 << 20;

/// Fewest papers or names that one pool task takes: a small build then runs
/// on its calling worker instead of waking the whole pool for microseconds.
const MIN_ITEMS_PER_TASK: usize = 1024;

/// Sorted gram counts of one normalized author name.
///
/// Matches `char_ngrams_counter` of the space-joined coauthor text: every
/// window without a space lies inside one name, so that counter is the sum of
/// these per-name counters. Normalized author names hold only `[a-z ]`, so a
/// window of characters is a window of bytes.
fn name_grams(name: &str) -> PyResult<Vec<(u32, u32)>> {
    let bytes = name.as_bytes();
    if !bytes
        .iter()
        .all(|byte| *byte == b' ' || byte.is_ascii_lowercase())
    {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "normalized author name {name:?} has characters outside [a-z ]"
        )));
    }
    let mut keys = Vec::with_capacity(3 * bytes.len());
    for width in 2..=4 {
        keys.extend(
            bytes
                .windows(width)
                .filter(|window| !window.contains(&b' '))
                .map(gram_key),
        );
    }
    keys.sort_unstable();
    let mut grams: Vec<(u32, u32)> = Vec::new();
    for key in keys {
        match grams.last_mut() {
            Some((last, count)) if *last == key => *count += 1,
            _ => grams.push((key, 1)),
        }
    }
    Ok(grams)
}

/// Sorted distinct ids and their multiplicities.
fn counted_ids(mut ids: Vec<u32>) -> (Vec<u32>, Vec<u32>) {
    ids.sort_unstable();
    let mut counts = Vec::new();
    let mut distinct = 0;
    for read in 0..ids.len() {
        let id = ids[read];
        match counts.last_mut() {
            Some(count) if ids[distinct - 1] == id => *count += 1,
            _ => {
                ids[distinct] = id;
                distinct += 1;
                counts.push(1);
            }
        }
    }
    ids.truncate(distinct);
    (ids, counts)
}

struct PaperEntry {
    coauthors: PaperCoauthors,
    /// `(position, name id)` of every author, sorted by position.
    authors: Vec<(i64, u32)>,
    /// Multiplicity of each id in `coauthors.names`.
    name_counts: Vec<u32>,
    /// Multiplicity of each id in `coauthors.blocks`.
    block_counts: Vec<u32>,
}

impl PaperEntry {
    fn build(
        paper_id: &str,
        mut authors: Vec<(i64, u32)>,
        name_blocks: &[u32],
        name_grams: &NameGrams,
        allocated: &std::sync::atomic::AtomicBool,
    ) -> PyResult<Self> {
        authors.sort_unstable_by_key(|(position, _)| *position);
        if let Some(pair) = authors.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "paper {paper_id:?} lists two authors at position {}",
                pair[0].0
            )));
        }
        let (names, name_counts) = counted_ids(authors.iter().map(|(_, name)| *name).collect());
        let (blocks, block_counts) = counted_ids(
            authors
                .iter()
                .map(|(_, name)| name_blocks[*name as usize])
                .collect(),
        );
        let occurrences: usize = authors
            .iter()
            .map(|(_, name)| name_grams.of(Some(*name)).len())
            .sum();
        // Dense tables pay for themselves only across the many big papers of a
        // build that ranks grams by frequency.
        let (grams, gram_total, dense_prefix) = match name_grams.ranked {
            Some(ranked) if occurrences >= DENSE_GRAM_SUM_MIN_OCCURRENCES => {
                let (grams, gram_total) = dense_gram_sum(
                    authors.iter().map(|(_, name)| name_grams.of(Some(*name))),
                    ranked,
                    allocated,
                );
                #[cfg(target_arch = "x86_64")]
                let dense_prefix = if std::arch::is_x86_feature_detected!("avx2") {
                    dense_gram_prefix(&grams)
                } else {
                    None
                };
                #[cfg(not(target_arch = "x86_64"))]
                let dense_prefix = None;
                (grams, gram_total, dense_prefix)
            }
            _ => {
                let mut grams = Vec::with_capacity(occurrences);
                grams.extend(
                    authors
                        .iter()
                        .flat_map(|(_, name)| name_grams.of(Some(*name)).iter().copied()),
                );
                grams.sort_unstable_by_key(|(key, _)| *key);
                let gram_total = grams.iter().map(|&(_, count)| u64::from(count)).sum();
                if gram_total <= MAX_PAPER_GRAM_TOTAL {
                    grams.dedup_by(|next, total| {
                        if next.0 == total.0 {
                            total.1 += next.1;
                            true
                        } else {
                            false
                        }
                    });
                    if grams.capacity() / 2 > grams.len() {
                        grams.shrink_to_fit();
                    }
                }
                (grams, gram_total, None)
            }
        };
        if gram_total > MAX_PAPER_GRAM_TOTAL {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "paper {paper_id:?} has {gram_total} coauthor n-grams; the limit is {MAX_PAPER_GRAM_TOTAL}"
            )));
        }
        Ok(Self {
            coauthors: PaperCoauthors {
                names,
                blocks,
                grams,
                gram_total: gram_total as u32,
                dense_prefix,
            },
            authors,
            name_counts,
            block_counts,
        })
    }
}

/// Big papers from which a build ranks grams by frequency: 9 in the s_feldman
/// block, 744 in s_lee's physics presplit block, thousands in big blocks.
const RANKED_GRAMS_MIN_BIG_PAPERS: usize = 64;

/// Gram occurrences from which a paper sums its grams in a dense table.
/// Thousand-author papers have tens of thousands of occurrences but far fewer
/// distinct grams, so sorting only the distinct ones is cheaper.
const DENSE_GRAM_SUM_MIN_OCCURRENCES: usize = 4096;

/// Number of frequency ranks stored as dense counts on big papers.
const DENSE_PREFIX_LEN: usize = 256;

fn dense_gram_prefix(grams: &[(u32, u32)]) -> Option<Box<[u16; DENSE_PREFIX_LEN]>> {
    let mut prefix = [0; DENSE_PREFIX_LEN];
    for &(rank, count) in grams {
        let Some(slot) = prefix.get_mut(rank as usize) else {
            break;
        };
        *slot = u16::try_from(count).ok()?;
    }
    Some(Box::new(prefix))
}

thread_local! {
    /// Per-thread count table over gram ranks; all zero between uses.
    static DENSE_GRAM_COUNTS: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn clear_dense_gram_counts_current_thread() {
    DENSE_GRAM_COUNTS.with(|counts| drop(std::mem::take(&mut *counts.borrow_mut())));
}

/// The summed `(rank, count)` list of several sorted gram lists, sorted by
/// rank, and the total count: what a sort and merge of all entries gives.
/// `ranked` bounds the lists' ranks; the table needs no slot beyond it.
fn dense_gram_sum<'a>(
    lists: impl Iterator<Item = &'a [(u32, u32)]>,
    ranked: usize,
    allocated: &std::sync::atomic::AtomicBool,
) -> (Vec<(u32, u32)>, u64) {
    DENSE_GRAM_COUNTS.with(|cell| {
        let mut counts = cell.borrow_mut();
        if counts.len() < ranked {
            counts.resize(ranked, 0);
            allocated.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let mut touched: Vec<u32> = Vec::new();
        let mut total = 0u64;
        for list in lists {
            for (key, count) in list {
                let slot = &mut counts[*key as usize];
                if *slot == 0 {
                    touched.push(*key);
                }
                *slot += u64::from(*count);
                total += u64::from(*count);
            }
        }
        touched.sort_unstable();
        let grams = touched
            .into_iter()
            .map(|key| {
                let count = std::mem::take(&mut counts[key as usize]);
                // A key's sum fits u32 whenever the paper passes the
                // MAX_PAPER_GRAM_TOTAL check; larger papers are rejected.
                (key, count.min(u64::from(u32::MAX)) as u32)
            })
            .collect();
        (grams, total)
    })
}

/// Build-time coauthor tables for the papers of a featurizer's signatures.
pub(crate) struct CoauthorTables {
    /// Papers in the order `build` received them.
    papers: Vec<PaperEntry>,
    /// Position of each paper in `papers`.
    index: HashMap<PaperId, usize>,
    name_blocks: Vec<u32>,
    name_grams: NameGrams,
}

fn sorted_distinct<T: AsRef<str> + Sync>(names: &[T], parallel: bool) -> Vec<(u64, &str)> {
    fn hash(name: &impl AsRef<str>) -> (u64, &str) {
        let name = name.as_ref();
        (crate::fnv64(name.as_bytes()), name)
    }
    let mut hashed: Vec<_> = if parallel {
        names.par_iter().map(hash).collect()
    } else {
        names.iter().map(hash).collect()
    };
    if parallel {
        hashed.par_sort_unstable();
    } else {
        hashed.sort_unstable();
    }
    hashed.dedup();
    hashed
}

fn lookup_hashed(hashed: &[(u64, &str)], name: &str) -> usize {
    let hash = crate::fnv64(name.as_bytes());
    let mut index = hashed.partition_point(|(entry, _)| *entry < hash);
    // Distinct names sharing a hash sit together, sorted by name.
    while hashed[index].1 != name {
        index += 1;
    }
    index
}

impl CoauthorTables {
    #[cfg(test)]
    fn build<'a>(
        papers: impl IntoIterator<Item = (&'a PaperId, &'a [(i64, String)])>,
        with_grams: bool,
    ) -> PyResult<Self> {
        Self::build_with_normalizer(papers, with_grams, std::borrow::Cow::Borrowed)
    }

    /// Aggregate raw authors, normalizing each distinct spelling once.
    pub(crate) fn build_raw<'a>(
        papers: impl IntoIterator<Item = (&'a PaperId, &'a [(i64, String)])>,
        with_grams: bool,
    ) -> PyResult<Self> {
        Self::build_with_normalizer(papers, with_grams, |name| {
            std::borrow::Cow::Owned(normalize_text_compat_native(name))
        })
    }

    fn build_with_normalizer<'a>(
        papers: impl IntoIterator<Item = (&'a PaperId, &'a [(i64, String)])>,
        with_grams: bool,
        normalize: impl Fn(&'a str) -> std::borrow::Cow<'a, str> + Sync,
    ) -> PyResult<Self> {
        let papers: Vec<_> = papers.into_iter().collect();
        let author_count: usize = papers.iter().map(|(_, authors)| authors.len()).sum();
        let parallel = author_count >= 4096 && rayon::current_num_threads() > 1;
        // Deduplicate each chunk before sorting across the whole collaboration.
        let chunk_names = |chunk: &[(&PaperId, &'a [(i64, String)])]| {
            let mut names: Vec<_> = chunk
                .iter()
                .flat_map(|(_, authors)| authors.iter())
                .map(|(_, name)| (crate::fnv64(name.as_bytes()), name.as_str()))
                .collect();
            names.sort_unstable();
            names.dedup();
            names
        };
        let raw_hashed = if parallel {
            let chunk = papers
                .len()
                .div_ceil(4 * rayon::current_num_threads())
                .max(4);
            let mut names: Vec<_> = papers
                .par_chunks(chunk)
                .flat_map_iter(chunk_names)
                .collect();
            names.par_sort_unstable();
            names.dedup();
            names
        } else {
            chunk_names(&papers)
        };
        let normalized: Vec<_> = if parallel {
            raw_hashed
                .par_iter()
                .with_min_len(64)
                .map(|&(_, name)| normalize(name))
                .collect()
        } else {
            raw_hashed
                .iter()
                .map(|&(_, name)| normalize(name))
                .collect()
        };
        let names_hashed = sorted_distinct(&normalized, parallel);
        if u32::try_from(names_hashed.len()).is_err() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "more than u32::MAX distinct coauthor names",
            ));
        }
        let norm_id = |name: &std::borrow::Cow<'_, str>| lookup_hashed(&names_hashed, name) as u32;
        let raw_norm_ids: Vec<_> = if parallel {
            normalized.par_iter().map(norm_id).collect()
        } else {
            normalized.iter().map(norm_id).collect()
        };
        let intern = |(paper_id, authors): (&'a PaperId, &'a [(i64, String)])| {
            let interned = authors
                .iter()
                .map(|(position, name)| (*position, raw_norm_ids[lookup_hashed(&raw_hashed, name)]))
                .collect();
            (paper_id, interned)
        };
        let paper_authors: Vec<_> = if parallel {
            papers.into_par_iter().with_min_len(4).map(intern).collect()
        } else {
            papers.into_iter().map(intern).collect()
        };
        drop(raw_norm_ids);
        drop(raw_hashed);
        let names: Vec<_> = names_hashed.into_iter().map(|(_, name)| name).collect();

        let block_names: Vec<String> = if parallel {
            names
                .par_iter()
                .with_min_len(64)
                .map(|name| compute_block_compat(name))
                .collect()
        } else {
            names
                .iter()
                .map(|name| compute_block_compat(name))
                .collect()
        };
        let distinct_blocks = sorted_distinct(&block_names, parallel);
        let block_id = |block: &String| lookup_hashed(&distinct_blocks, block) as u32;
        let name_blocks: Vec<_> = if parallel {
            block_names.par_iter().map(block_id).collect()
        } else {
            block_names.iter().map(block_id).collect()
        };
        drop(distinct_blocks);
        drop(block_names);

        let name_grams = if with_grams {
            NameGrams::build(&names, &paper_authors, parallel)?
        } else {
            NameGrams::empty(names.len())
        };
        let clone_id = |(paper_id, _): &(&PaperId, Vec<(i64, u32)>)| (*paper_id).clone();
        let paper_ids: Vec<_> = if parallel {
            paper_authors.par_iter().map(clone_id).collect()
        } else {
            paper_authors.iter().map(clone_id).collect()
        };
        struct DenseGramCountsGuard {
            allocated: std::sync::atomic::AtomicBool,
            parallel: bool,
        }

        impl Drop for DenseGramCountsGuard {
            fn drop(&mut self) {
                // Release build scratch space even when a paper fails to build.
                if self.allocated.load(std::sync::atomic::Ordering::Relaxed) {
                    clear_dense_gram_counts_current_thread();
                    if self.parallel {
                        rayon::broadcast(|_| clear_dense_gram_counts_current_thread());
                    }
                }
            }
        }

        let dense_gram_guard = DenseGramCountsGuard {
            allocated: std::sync::atomic::AtomicBool::new(false),
            parallel,
        };
        let build_paper = |(paper_id, authors): (&PaperId, Vec<(i64, u32)>)| {
            PaperEntry::build(
                paper_id,
                authors,
                &name_blocks,
                &name_grams,
                &dense_gram_guard.allocated,
            )
        };
        let papers = if parallel {
            paper_authors
                .into_par_iter()
                .with_min_len(4)
                .map(build_paper)
                .collect::<PyResult<Vec<_>>>()?
        } else {
            paper_authors
                .into_iter()
                .map(build_paper)
                .collect::<PyResult<Vec<_>>>()?
        };
        let mut index: HashMap<PaperId, usize> =
            HashMap::with_capacity_and_hasher(paper_ids.len(), Default::default());
        index.extend(
            paper_ids
                .into_iter()
                .enumerate()
                .map(|(position, paper_id)| (paper_id, position)),
        );
        Ok(Self {
            papers,
            index,
            name_blocks,
            name_grams,
        })
    }

    /// Own-author record of a signature at `position` on `paper_id`.
    ///
    /// Panics if `paper_id` was not among the built papers.
    pub(crate) fn signature(&self, paper_id: &str, position: i64) -> SignatureCoauthors {
        let paper = &self.papers[*self
            .index
            .get(paper_id)
            .expect("every signature's paper has coauthor tables")];
        let Ok(author) = paper
            .authors
            .binary_search_by_key(&position, |(author_position, _)| *author_position)
        else {
            return SignatureCoauthors::default();
        };
        let name = paper.authors[author].1;
        let block = self.name_blocks[name as usize];
        let unique = |ids: &[u32], counts: &[u32], id: u32| {
            let index = ids.binary_search(&id).expect("own id is on its paper");
            (counts[index] == 1).then_some(id)
        };
        SignatureCoauthors {
            own_name: Some(name),
            removed_name: unique(&paper.coauthors.names, &paper.name_counts, name),
            removed_block: unique(&paper.coauthors.blocks, &paper.block_counts, block),
        }
    }

    /// Per-paper aggregates for `PaperData`, in the order `build` received the
    /// papers, and the name gram table the featurizer keeps for subtracting
    /// own authors.
    pub(crate) fn into_paper_list(self) -> (Vec<PaperCoauthors>, NameGrams) {
        let papers = self
            .papers
            .into_iter()
            .map(|entry| entry.coauthors)
            .collect();
        (papers, self.name_grams)
    }

    #[cfg(test)]
    pub(crate) fn into_parts(self) -> (HashMap<PaperId, PaperCoauthors>, NameGrams) {
        let mut coauthors: Vec<Option<PaperCoauthors>> = self
            .papers
            .into_iter()
            .map(|entry| Some(entry.coauthors))
            .collect();
        let papers = self
            .index
            .into_iter()
            .map(|(paper_id, position)| {
                (
                    paper_id,
                    coauthors[position].take().expect("one index per paper"),
                )
            })
            .collect();
        (papers, self.name_grams)
    }
}

/// `coauthor_overlap`, `coauthor_similarity` and `coauthor_match` of one pair.
pub(crate) struct CoauthorPairFeatures {
    pub(crate) block_overlap: f64,
    pub(crate) gram_similarity: f64,
    pub(crate) name_match: f64,
}

/// The three coauthor features of one pair; `gram_similarity` is NaN unless
/// `with_gram_similarity`, since callers that read only the set features skip
/// the costliest one.
pub(crate) fn coauthor_pair_features(
    paper1: &PaperCoauthors,
    signature1: &SignatureCoauthors,
    paper2: &PaperCoauthors,
    signature2: &SignatureCoauthors,
    name_grams: &NameGrams,
    with_gram_similarity: bool,
) -> CoauthorPairFeatures {
    CoauthorPairFeatures {
        block_overlap: removed_set_jaccard(
            &paper1.blocks,
            signature1.removed_block,
            &paper2.blocks,
            signature2.removed_block,
        ),
        gram_similarity: if with_gram_similarity {
            removed_gram_jaccard(
                paper1,
                name_grams.of(signature1.own_name),
                paper2,
                name_grams.of(signature2.own_name),
            )
        } else {
            f64::NAN
        },
        name_match: removed_set_jaccard(
            &paper1.names,
            signature1.removed_name,
            &paper2.names,
            signature2.removed_name,
        ),
    }
}

/// Jaccard of `set1 \ {removed1}` and `set2 \ {removed2}`, NaN if either is empty.
///
/// Each removed id, when present, is a member of its own set.
fn removed_set_jaccard(
    set1: &[u32],
    removed1: Option<u32>,
    set2: &[u32],
    removed2: Option<u32>,
) -> f64 {
    let len1 = set1.len() - usize::from(removed1.is_some());
    let len2 = set2.len() - usize::from(removed2.is_some());
    if len1 == 0 || len2 == 0 {
        return f64::NAN;
    }
    // (set1 ∩ set2) \ {removed1, removed2}: removed1 is in the intersection iff
    // it is in set2, and likewise removed2.
    let shared1 = removed1.filter(|id| set2.binary_search(id).is_ok());
    let shared2 = removed2.filter(|id| set1.binary_search(id).is_ok());
    let removed_shared = match (shared1, shared2) {
        (Some(id1), Some(id2)) if id1 == id2 => 1,
        _ => usize::from(shared1.is_some()) + usize::from(shared2.is_some()),
    };
    let intersection = sorted_intersection_count(set1, set2) - removed_shared;
    let union = len1 + len2 - intersection;
    (intersection as f64) / (union as f64)
}

fn sorted_intersection_count(set1: &[u32], set2: &[u32]) -> usize {
    let (shorter, longer) = (set1.len().min(set2.len()), set1.len().max(set2.len()));
    #[cfg(target_arch = "x86_64")]
    if shorter >= ID_BLOCK
        && longer < shorter.saturating_mul(SIMD_MERGE_MAX_RATIO)
        && std::arch::is_x86_feature_detected!("avx2")
    {
        // SAFETY: AVX2 was detected above.
        return unsafe { sorted_intersection_count_avx2(set1, set2) };
    }
    let _ = (shorter, longer);
    let mut count = 0;
    for_each_common(
        set1,
        set2,
        |id| *id,
        |_, _| {
            count += 1;
            true
        },
    );
    count
}

/// Ids compared per side per step by `sorted_intersection_count_avx2`.
const ID_BLOCK: usize = 8;

/// Largest size ratio of two sorted lists merged with AVX2. A block merge
/// skips the longer list's blocks below the next shorter-list key at a
/// fraction of a cycle per entry, while a search per entry of the shorter
/// list costs about a hundred cycles, so the merge wins well past 4x.
const SIMD_MERGE_MAX_RATIO: usize = 128;

/// Number of ids two sorted, distinct id lists share.
///
/// Eight ids per side are compared all against all per step. Ids are
/// distinct within each list, so each shared id matches exactly once.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sorted_intersection_count_avx2(set1: &[u32], set2: &[u32]) -> usize {
    use std::arch::x86_64::*;
    debug_assert!(set1.windows(2).all(|pair| pair[0] < pair[1]));
    debug_assert!(set2.windows(2).all(|pair| pair[0] < pair[1]));
    let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let (n1, n2) = (set1.len(), set2.len());
    let (mut i, mut j) = (0usize, 0usize);
    let mut count = 0usize;
    while i + ID_BLOCK <= n1 && j + ID_BLOCK <= n2 {
        // Skip a block entirely below the other side's block, as
        // `gram_min_sum_avx2` does.
        if *set2.get_unchecked(j + ID_BLOCK - 1) < *set1.get_unchecked(i) {
            j += ID_BLOCK;
            continue;
        }
        if *set1.get_unchecked(i + ID_BLOCK - 1) < *set2.get_unchecked(j) {
            i += ID_BLOCK;
            continue;
        }
        let ids1 = _mm256_loadu_si256(set1.as_ptr().add(i) as *const __m256i);
        let ids2 = _mm256_loadu_si256(set2.as_ptr().add(j) as *const __m256i);
        let mut equal = _mm256_cmpeq_epi32(ids1, ids2);
        for rotation in 1..ID_BLOCK as i32 {
            let index = _mm256_and_si256(
                _mm256_add_epi32(lanes, _mm256_set1_epi32(rotation)),
                _mm256_set1_epi32(7),
            );
            let rotated = _mm256_permutevar8x32_epi32(ids2, index);
            equal = _mm256_or_si256(equal, _mm256_cmpeq_epi32(ids1, rotated));
        }
        count += (_mm256_movemask_ps(_mm256_castsi256_ps(equal)) as u32).count_ones() as usize;
        let last1 = *set1.get_unchecked(i + ID_BLOCK - 1);
        let last2 = *set2.get_unchecked(j + ID_BLOCK - 1);
        i += ID_BLOCK * usize::from(last1 <= last2);
        j += ID_BLOCK * usize::from(last2 <= last1);
    }
    while i < n1 && j < n2 {
        let (id1, id2) = (*set1.get_unchecked(i), *set2.get_unchecked(j));
        count += usize::from(id1 == id2);
        i += usize::from(id1 <= id2);
        j += usize::from(id2 <= id1);
    }
    count
}

/// `binary_search_by_key` for `target` in key-sorted `items`, costing the log
/// of the target's position rather than of the length.
fn gallop<T>(items: &[T], target: u32, key: impl Fn(&T) -> u32) -> Result<usize, usize> {
    let mut bound = 1usize;
    while bound <= items.len() && key(&items[bound - 1]) < target {
        bound <<= 1;
    }
    // items[..bound / 2] is below the target; items[bound - 1] is not.
    let start = bound >> 1;
    let end = bound.min(items.len());
    match items[start..end].binary_search_by_key(&target, key) {
        Ok(offset) => Ok(start + offset),
        Err(offset) => Err(start + offset),
    }
}

/// Call `on_common(item1, item2)` for every key the sorted, key-distinct
/// slices share, in increasing key order, until it returns false.
fn for_each_common<T>(
    items1: &[T],
    items2: &[T],
    key: impl Fn(&T) -> u32,
    mut on_common: impl FnMut(&T, &T) -> bool,
) {
    let (small, large, swapped) = if items1.len() <= items2.len() {
        (items1, items2, false)
    } else {
        (items2, items1, true)
    };
    let mut emit = |small_item: &T, large_item: &T| -> bool {
        if swapped {
            on_common(large_item, small_item)
        } else {
            on_common(small_item, large_item)
        }
    };
    if large.len() >= small.len().saturating_mul(4) {
        // Gallop from the previous match: a search costs the log of the gap
        // to the next key rather than of the whole remaining list.
        let mut low = 0;
        for small_item in small {
            let rest = &large[low..];
            match gallop(rest, key(small_item), &key) {
                Ok(offset) => {
                    if !emit(small_item, &rest[offset]) {
                        return;
                    }
                    low += offset + 1;
                }
                Err(offset) => low += offset,
            }
        }
        return;
    }
    let (mut small_index, mut large_index) = (0, 0);
    while small_index < small.len() && large_index < large.len() {
        let (small_key, large_key) = (key(&small[small_index]), key(&large[large_index]));
        if small_key == large_key && !emit(&small[small_index], &large[large_index]) {
            return;
        }
        // Advance without a key-dependent branch; equal keys move both, as before.
        small_index += usize::from(small_key <= large_key);
        large_index += usize::from(large_key <= small_key);
    }
}

/// Gram entries compared per side per step by `gram_min_sum_avx2`.
const GRAM_BLOCK: usize = 8;

/// Above this ratio, scalar galloping also avoids the separate own-gram scan.
#[cfg(target_arch = "x86_64")]
const SIMD_GRAM_MERGE_MAX_RATIO: usize = 32;

/// Skip full blocks below `target`, leaving any partial block for the tail.
#[cfg(target_arch = "x86_64")]
#[inline]
fn skip_gram_blocks(grams: &[(u32, u32)], start: usize, target: u32) -> usize {
    let blocks = (grams.len() - start) / GRAM_BLOCK;
    let below = |block: usize| grams[start + (block + 1) * GRAM_BLOCK - 1].0 < target;
    // The caller already ruled out block zero. Gallop over the remaining
    // block ends, then find the first block that can contain the target.
    let mut low = 1;
    let mut high = 1;
    while high < blocks && below(high) {
        low = high + 1;
        high *= 2;
    }
    high = high.min(blocks);
    while low < high {
        let mid = low + (high - low) / 2;
        if below(mid) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    start + low * GRAM_BLOCK
}

/// Sum, over the keys two sorted, key-distinct gram lists share, of the
/// smaller count. Stops once the sum reaches `stop_at`: the result is the
/// full sum when that is below `stop_at`, and otherwise a partial sum at or
/// above it.
///
/// Eight keys per side are compared all against all per step, and the
/// minimums of equal keys are added in lanes without branches. Lanes cannot
/// overflow: each adds at most the counts of one list, whose total fits
/// `MAX_PAPER_GRAM_TOTAL`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gram_min_sum_avx2(grams1: &[(u32, u32)], grams2: &[(u32, u32)], stop_at: u64) -> u64 {
    use std::arch::x86_64::*;
    debug_assert!(grams1.windows(2).all(|pair| pair[0].0 < pair[1].0));
    debug_assert!(grams2.windows(2).all(|pair| pair[0].0 < pair[1].0));
    // (key, count) pairs are 8 bytes; gather keys into lanes 0..4 and counts into 4..8.
    let split = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    let load = |grams: &[(u32, u32)], at: usize| -> (__m256i, __m256i) {
        let low = _mm256_permutevar8x32_epi32(
            _mm256_loadu_si256(grams.as_ptr().add(at) as *const __m256i),
            split,
        );
        let high = _mm256_permutevar8x32_epi32(
            _mm256_loadu_si256(grams.as_ptr().add(at + 4) as *const __m256i),
            split,
        );
        (
            _mm256_permute2x128_si256::<0x20>(low, high),
            _mm256_permute2x128_si256::<0x31>(low, high),
        )
    };
    let lane_sum = |lanes: __m256i| -> u64 {
        let half = _mm_add_epi32(
            _mm256_castsi256_si128(lanes),
            _mm256_extracti128_si256::<1>(lanes),
        );
        let quarter = _mm_add_epi32(half, _mm_unpackhi_epi64(half, half));
        let total = _mm_add_epi32(quarter, _mm_shuffle_epi32::<0b01>(quarter));
        u64::from(_mm_cvtsi128_si32(total) as u32)
    };
    let (n1, n2) = (grams1.len(), grams2.len());
    let (mut i, mut j) = (0usize, 0usize);
    let mut sums = _mm256_setzero_si256();
    while i + GRAM_BLOCK <= n1 && j + GRAM_BLOCK <= n2 {
        // A block entirely below the other side's block shares no key with
        // it or with anything after it. Skip runs of such blocks together.
        let (first1, first2) = (grams1.get_unchecked(i).0, grams2.get_unchecked(j).0);
        if grams2.get_unchecked(j + GRAM_BLOCK - 1).0 < first1 {
            j = skip_gram_blocks(grams2, j, first1);
            continue;
        }
        if grams1.get_unchecked(i + GRAM_BLOCK - 1).0 < first2 {
            i = skip_gram_blocks(grams1, i, first2);
            continue;
        }
        let (keys1, counts1) = load(grams1, i);
        // Broadcast each of the other side's entries from memory: a load, no shuffle.
        for &(key2, count2) in grams2.get_unchecked(j..j + GRAM_BLOCK) {
            let equal = _mm256_cmpeq_epi32(keys1, _mm256_set1_epi32(key2 as i32));
            let smaller = _mm256_min_epu32(counts1, _mm256_set1_epi32(count2 as i32));
            sums = _mm256_add_epi32(sums, _mm256_and_si256(equal, smaller));
        }
        if lane_sum(sums) >= stop_at {
            return lane_sum(sums);
        }
        let last1 = grams1.get_unchecked(i + GRAM_BLOCK - 1).0;
        let last2 = grams2.get_unchecked(j + GRAM_BLOCK - 1).0;
        i += GRAM_BLOCK * usize::from(last1 <= last2);
        j += GRAM_BLOCK * usize::from(last2 <= last1);
    }
    let mut sum = lane_sum(sums);
    while i < n1 && j < n2 && sum < stop_at {
        let (key1, count1) = *grams1.get_unchecked(i);
        let (key2, count2) = *grams2.get_unchecked(j);
        if key1 == key2 {
            sum += u64::from(count1.min(count2));
        }
        i += usize::from(key1 <= key2);
        j += usize::from(key2 <= key1);
    }
    sum
}

/// Sum the unsigned minimum count at each rank in the two prefixes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dense_prefix_min_sum_avx2(
    prefix1: &[u16; DENSE_PREFIX_LEN],
    prefix2: &[u16; DENSE_PREFIX_LEN],
) -> u64 {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let (mut low, mut high) = (zero, zero);
    for (first, second) in prefix1.chunks_exact(16).zip(prefix2.chunks_exact(16)) {
        // SAFETY: Each slice has 16 u16 counts, exactly one unaligned vector.
        let (a, b) = unsafe {
            (
                _mm256_loadu_si256(first.as_ptr().cast()),
                _mm256_loadu_si256(second.as_ptr().cast()),
            )
        };
        let minima = _mm256_min_epu16(a, b);
        // Zero-extend counts before summing so all u16 values are valid.
        low = _mm256_add_epi32(low, _mm256_unpacklo_epi16(minima, zero));
        high = _mm256_add_epi32(high, _mm256_unpackhi_epi16(minima, zero));
    }
    let mut lanes = [0u32; 8];
    // SAFETY: The destination holds all eight u32 lanes.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), _mm256_add_epi32(low, high)) };
    u64::from(lanes.iter().sum::<u32>())
}

/// Count of `key` in a sorted gram list, found by scanning forward from the
/// previous lookup eight entries per AVX2 compare; keys must be looked up in
/// increasing order. Lookups land a few entries apart, where a gallop's
/// data-dependent branches mispredict.
#[cfg(target_arch = "x86_64")]
struct GramScan<'a> {
    grams: &'a [(u32, u32)],
    next: usize,
}

#[cfg(target_arch = "x86_64")]
impl GramScan<'_> {
    /// # Safety
    /// The CPU supports AVX2.
    #[inline(always)]
    unsafe fn count(&mut self, key: u32) -> u32 {
        use std::arch::x86_64::*;
        let grams = self.grams;
        // SAFETY: the caller guarantees AVX2; each load reads the eight
        // entries `next..next + 8`, which the loop condition keeps in bounds.
        unsafe {
            // Bias both sides so signed compares order the unsigned keys.
            let bias = _mm256_set1_epi32(i32::MIN);
            let target = _mm256_set1_epi32((key ^ 0x8000_0000) as i32);
            while self.next + 8 <= grams.len() {
                let at = grams.as_ptr().add(self.next) as *const __m256i;
                let low = _mm256_xor_si256(_mm256_loadu_si256(at), bias);
                let high = _mm256_xor_si256(_mm256_loadu_si256(at.add(1)), bias);
                // Keys sit in the even dwords; keys below the target form a prefix.
                let below_low =
                    _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(target, low)));
                let below_high =
                    _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(target, high)));
                let below = (below_low as u32 & 0x55) | ((below_high as u32 & 0x55) << 8);
                if below != 0x5555 {
                    // Odd bits set, so the trailing ones are the below-keys' bits.
                    self.next += ((!(below | 0xAAAA)).trailing_zeros() / 2) as usize;
                    let (gram, count) = *grams.get_unchecked(self.next);
                    if gram == key {
                        self.next += 1;
                        return count;
                    }
                    return 0;
                }
                self.next += 8;
            }
        }
        while self.next < grams.len() && grams[self.next].0 < key {
            self.next += 1;
        }
        match grams.get(self.next) {
            Some(&(gram, count)) if gram == key => {
                self.next += 1;
                count
            }
            _ => 0,
        }
    }
}

/// Over the grams of either own author that both papers have: the smaller
/// paper count minus the smaller count without the own authors. Subtracted
/// from the sum of smaller paper counts, it gives the coauthor intersection.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn own_gram_excess_avx2(
    paper1: &PaperCoauthors,
    own1: &[(u32, u32)],
    paper2: &PaperCoauthors,
    own2: &[(u32, u32)],
) -> u64 {
    let mut counts1 = GramScan {
        grams: &paper1.grams,
        next: 0,
    };
    let mut counts2 = GramScan {
        grams: &paper2.grams,
        next: 0,
    };
    let (mut a, mut b) = (0usize, 0usize);
    let mut excess = 0u64;
    while a < own1.len() || b < own2.len() {
        let key = match (own1.get(a), own2.get(b)) {
            (Some((key1, _)), Some((key2, _))) => (*key1).min(*key2),
            (Some((key, _)), None) | (None, Some((key, _))) => *key,
            (None, None) => unreachable!("the loop runs while either list has keys"),
        };
        let own_count = |own: &[(u32, u32)], at: &mut usize| match own.get(*at) {
            Some((own_key, count)) if *own_key == key => {
                *at += 1;
                *count
            }
            _ => 0,
        };
        let (own_count1, own_count2) = (own_count(own1, &mut a), own_count(own2, &mut b));
        // SAFETY: AVX2 is enabled here.
        let (count1, count2) = unsafe { (counts1.count(key), counts2.count(key)) };
        if count1 > 0 && count2 > 0 {
            // Each paper's count includes its own author's.
            excess +=
                u64::from(count1.min(count2) - (count1 - own_count1).min(count2 - own_count2));
        }
    }
    excess
}

/// Counts of a sorted gram list, looked up with nondecreasing keys.
struct OwnGramCursor<'a> {
    grams: &'a [(u32, u32)],
    next: usize,
}

impl OwnGramCursor<'_> {
    fn count(&mut self, key: u32) -> u32 {
        while self.next < self.grams.len() && self.grams[self.next].0 < key {
            self.next += 1;
        }
        match self.grams.get(self.next) {
            Some((own_key, count)) if *own_key == key => *count,
            _ => 0,
        }
    }
}

/// Capped Jaccard of `paper1.grams - own1` and `paper2.grams - own2`, NaN if either is empty.
///
/// Each own gram list is one author's grams on its paper, so the differences
/// are the signatures' coauthor gram counters.
fn removed_gram_jaccard(
    paper1: &PaperCoauthors,
    own1: &[(u32, u32)],
    paper2: &PaperCoauthors,
    own2: &[(u32, u32)],
) -> f64 {
    removed_gram_jaccard_with(paper1, own1, paper2, own2, true)
}

/// `removed_gram_jaccard`, with the AVX2 path when `allow_simd` and the lists suit it.
fn removed_gram_jaccard_with(
    paper1: &PaperCoauthors,
    own1: &[(u32, u32)],
    paper2: &PaperCoauthors,
    own2: &[(u32, u32)],
    allow_simd: bool,
) -> f64 {
    let own_total = |own: &[(u32, u32)]| own.iter().map(|(_, count)| *count).sum::<u32>();
    let (own_total1, own_total2) = (own_total(own1), own_total(own2));
    let sum1 = paper1.gram_total - own_total1;
    let sum2 = paper2.gram_total - own_total2;
    if sum1 == 0 || sum2 == 0 {
        return f64::NAN;
    }
    // The intersection is at most each side's total, so once it reaches the
    // cap the union is above the cap too, and the score is clamped to exactly
    // 1.0. Terms are nonnegative, so a partial sum at the cap decides it.
    // Large author lists reach the cap early: gram keys are frequency ranks.
    let (shorter, longer) = if paper1.grams.len() <= paper2.grams.len() {
        (paper1.grams.len(), paper2.grams.len())
    } else {
        (paper2.grams.len(), paper1.grams.len())
    };
    #[cfg(target_arch = "x86_64")]
    let simd_merge =
        shorter >= GRAM_BLOCK && longer < shorter.saturating_mul(SIMD_GRAM_MERGE_MAX_RATIO);
    #[cfg(target_arch = "x86_64")]
    let prefixes = paper1
        .dense_prefix
        .as_deref()
        .zip(paper2.dense_prefix.as_deref());
    #[cfg(target_arch = "x86_64")]
    if allow_simd
        && (simd_merge || prefixes.is_some())
        && std::arch::is_x86_feature_detected!("avx2")
    {
        // Removing the own authors lowers a shared gram's smaller count by
        // at most its own counts, so the intersection is at least the paper
        // sum minus both own totals; past this bound it is at the cap.
        let stop_at =
            GRAM_SIMILARITY_DENOMINATOR_MAX_COUNT + u64::from(own_total1) + u64::from(own_total2);
        if let Some((prefix1, prefix2)) = prefixes {
            // SAFETY: AVX2 was detected above.
            if unsafe { dense_prefix_min_sum_avx2(prefix1, prefix2) } >= stop_at {
                return 1.0;
            }
        }
        if simd_merge {
            // SAFETY: AVX2 was detected above.
            let shared = unsafe { gram_min_sum_avx2(&paper1.grams, &paper2.grams, stop_at) };
            if shared >= stop_at {
                return 1.0;
            }
            // SAFETY: AVX2 was detected above.
            let intersection = shared - unsafe { own_gram_excess_avx2(paper1, own1, paper2, own2) };
            return capped_gram_jaccard(intersection, sum1, sum2);
        }
    }
    let _ = (allow_simd, shorter, longer);
    let mut own1 = OwnGramCursor {
        grams: own1,
        next: 0,
    };
    let mut own2 = OwnGramCursor {
        grams: own2,
        next: 0,
    };
    let mut intersection = 0u64;
    for_each_common(
        &paper1.grams,
        &paper2.grams,
        |(key, _)| *key,
        |(key, count1), (_, count2)| {
            let count1 = count1 - own1.count(*key);
            let count2 = count2 - own2.count(*key);
            intersection += u64::from(count1.min(count2));
            intersection < GRAM_SIMILARITY_DENOMINATOR_MAX_COUNT
        },
    );
    capped_gram_jaccard(intersection, sum1, sum2)
}

/// `counter_jaccard` with the capped denominator, from integer totals.
fn capped_gram_jaccard(intersection: u64, sum1: u32, sum2: u32) -> f64 {
    if intersection >= GRAM_SIMILARITY_DENOMINATOR_MAX_COUNT {
        return 1.0;
    }
    let intersection = intersection as f64;
    let union = f64::from(sum1) + f64::from(sum2) - intersection;
    let score = intersection / union.min(GRAM_SIMILARITY_DENOMINATOR_MAX);
    if score > 1.0 {
        1.0
    } else {
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::counter_jaccard_data;
    use crate::HashSet;
    use crate::{fnv64, CounterData};

    /// The per-signature coauthor records this module replaces, built exactly
    /// as `preprocess_stage_signatures` did.
    struct ReferenceCoauthors {
        coauthors: Option<HashSet<String>>,
        blocks: Option<HashSet<String>>,
        grams: Option<CounterData>,
    }

    fn reference_char_ngrams_counter(text: &str) -> HashMap<String, usize> {
        let chars: Vec<char> = text.chars().collect();
        let mut out: HashMap<String, usize> = HashMap::default();
        for width in [2usize, 3usize, 4usize] {
            if chars.len() < width {
                continue;
            }
            for idx in 0..=(chars.len() - width) {
                let window = &chars[idx..idx + width];
                if window.contains(&' ') {
                    continue;
                }
                let gram: String = window.iter().collect();
                *out.entry(gram).or_insert(0) += 1;
            }
        }
        out
    }

    fn reference_counter_data(counter: HashMap<String, usize>) -> Option<CounterData> {
        if counter.is_empty() {
            return None;
        }
        let mut entries: Vec<(u64, f32)> = counter
            .iter()
            .map(|(gram, count)| (fnv64(gram.as_bytes()), *count as f32))
            .collect();
        entries.sort_unstable_by_key(|entry| entry.0);
        let sum: f32 = entries.iter().map(|entry| entry.1).sum();
        Some(CounterData::new(entries, sum))
    }

    fn reference_coauthors(
        authors: &[(i64, String)],
        position: i64,
        preprocess: bool,
    ) -> ReferenceCoauthors {
        let coauthor_list: Vec<String> = authors
            .iter()
            .filter(|(author_position, _)| *author_position != position)
            .map(|(_, name)| name.clone())
            .collect();
        let coauthors = (!coauthor_list.is_empty())
            .then(|| coauthor_list.iter().cloned().collect::<HashSet<String>>());
        let blocks: HashSet<String> = coauthor_list
            .iter()
            .map(|name| compute_block_compat(name))
            .collect();
        let text = coauthor_list.join(" ");
        ReferenceCoauthors {
            coauthors,
            blocks: (!blocks.is_empty()).then_some(blocks),
            grams: if preprocess && !text.is_empty() {
                reference_counter_data(reference_char_ngrams_counter(&text))
            } else {
                None
            },
        }
    }

    fn reference_set_jaccard(
        set1: &Option<HashSet<String>>,
        set2: &Option<HashSet<String>>,
    ) -> f64 {
        let (Some(s1), Some(s2)) = (set1.as_ref(), set2.as_ref()) else {
            return f64::NAN;
        };
        if s1.is_empty() || s2.is_empty() {
            return f64::NAN;
        }
        let intersection = s1.intersection(s2).count();
        let union = s1.len() + s2.len() - intersection;
        if union == 0 {
            return f64::NAN;
        }
        (intersection as f64) / (union as f64)
    }

    fn reference_features(first: &ReferenceCoauthors, second: &ReferenceCoauthors) -> [u64; 3] {
        [
            reference_set_jaccard(&first.blocks, &second.blocks).to_bits(),
            counter_jaccard_data(&first.grams, &second.grams, 5000.0).to_bits(),
            reference_set_jaccard(&first.coauthors, &second.coauthors).to_bits(),
        ]
    }

    struct Lcg(u64);

    impl Lcg {
        fn below(&mut self, bound: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) % bound as u64) as usize
        }
    }

    /// Papers with duplicate names, shared blocks, blank and one-letter names,
    /// a giant author list, and a paper whose only author is the signature.
    fn synthetic_papers(giant_authors: usize) -> Vec<(PaperId, Vec<(i64, String)>)> {
        let firsts = ["a", "anna", "bo", "j", "jian", "maria", "x", "", "li wei"];
        let lasts = ["wang", "li", "smith", "o neil", "zz", "", "garcia lopez"];
        let mut rng = Lcg(7);
        let name = |rng: &mut Lcg| {
            let first = firsts[rng.below(firsts.len())];
            let last = lasts[rng.below(lasts.len())];
            [first, last]
                .into_iter()
                .filter(|part| !part.is_empty())
                .collect::<Vec<_>>()
                .join(" ")
        };
        let mut papers = vec![
            (
                "giant".to_string(),
                (0..giant_authors)
                    .map(|position| (position as i64 * 2, name(&mut rng)))
                    .collect(),
            ),
            ("solo".to_string(), vec![(0, "anna li".to_string())]),
            (
                "blanks".to_string(),
                vec![
                    (0, "j wang".to_string()),
                    (1, String::new()),
                    (2, String::new()),
                ],
            ),
            (
                "letters".to_string(),
                vec![
                    (0, "x".to_string()),
                    (1, "a".to_string()),
                    (2, "bo".to_string()),
                ],
            ),
            (
                "twins".to_string(),
                vec![
                    (0, "jian wang".to_string()),
                    (1, "jian wang".to_string()),
                    (5, "j wang".to_string()),
                ],
            ),
        ];
        for paper in 0..40 {
            let authors = 1 + rng.below(12);
            papers.push((
                format!("small{paper}"),
                (0..authors)
                    .map(|position| (position as i64, name(&mut rng)))
                    .collect(),
            ));
        }
        papers
    }

    /// Signatures at every author position (every `giant_stride`-th on the
    /// giant paper), plus a position no author holds on each paper.
    fn synthetic_signatures(
        papers: &[(PaperId, Vec<(i64, String)>)],
        giant_stride: usize,
    ) -> Vec<(usize, i64)> {
        let mut signatures = Vec::new();
        for (paper_index, (paper_id, authors)) in papers.iter().enumerate() {
            let stride = if paper_id == "giant" { giant_stride } else { 1 };
            for (position, _) in authors.iter().step_by(stride) {
                signatures.push((paper_index, *position));
            }
            signatures.push((paper_index, 1_000_001));
        }
        signatures
    }

    fn assert_matches_reference(giant_authors: usize, giant_stride: usize, preprocess: bool) {
        let papers = synthetic_papers(giant_authors);
        let tables = CoauthorTables::build(
            papers
                .iter()
                .map(|(paper_id, authors)| (paper_id, authors.as_slice())),
            preprocess,
        )
        .expect("synthetic papers build");
        let signatures = synthetic_signatures(&papers, giant_stride);
        let records: Vec<SignatureCoauthors> = signatures
            .iter()
            .map(|(paper, position)| tables.signature(&papers[*paper].0, *position))
            .collect();
        let references: Vec<ReferenceCoauthors> = signatures
            .iter()
            .map(|(paper, position)| reference_coauthors(&papers[*paper].1, *position, preprocess))
            .collect();
        let (paper_coauthors, name_grams) = tables.into_parts();
        let (mut missing, mut fractional) = ([0usize; 3], [0usize; 3]);
        let mut rng = Lcg(11);
        for first in 0..signatures.len() {
            for _ in 0..40 {
                let second = rng.below(signatures.len());
                let paper1 = &paper_coauthors[&papers[signatures[first].0].0];
                let paper2 = &paper_coauthors[&papers[signatures[second].0].0];
                let features = coauthor_pair_features(
                    paper1,
                    &records[first],
                    paper2,
                    &records[second],
                    &name_grams,
                    true,
                );
                let observed = [
                    features.block_overlap.to_bits(),
                    features.gram_similarity.to_bits(),
                    features.name_match.to_bits(),
                ];
                let expected = reference_features(&references[first], &references[second]);
                assert_eq!(
                    observed, expected,
                    "signatures {:?} and {:?}",
                    signatures[first], signatures[second]
                );
                for (feature, value) in [
                    features.block_overlap,
                    features.gram_similarity,
                    features.name_match,
                ]
                .into_iter()
                .enumerate()
                {
                    if value.is_nan() {
                        missing[feature] += 1;
                    } else if value > 0.0 && value < 1.0 {
                        fractional[feature] += 1;
                    }
                }
            }
        }
        // The comparison covers missing and strictly fractional values of each feature.
        let grams_expected = usize::from(preprocess);
        assert!(missing.iter().all(|count| *count > 0), "{missing:?}");
        assert!(fractional[0] > 100 && fractional[2] > 100, "{fractional:?}");
        assert_eq!(fractional[1] > 100, grams_expected == 1, "{fractional:?}");
    }

    fn random_grams(rng: &mut Lcg, universe: usize, max_len: usize) -> Vec<(u32, u32)> {
        let len = rng.below(max_len);
        let mut keys: Vec<u32> = (0..len).map(|_| rng.below(universe) as u32).collect();
        keys.sort_unstable();
        keys.dedup();
        keys.into_iter()
            .map(|key| (key, 1 + rng.below(9) as u32))
            .collect()
    }

    #[test]
    fn merges_find_exactly_the_shared_keys() {
        let mut rng = Lcg(23);
        for _ in 0..5_000 {
            let universe = 1 + rng.below(3_000);
            let first = random_grams(&mut rng, universe, 700);
            let second = random_grams(&mut rng, universe, 700);
            let second_counts: HashMap<u32, u32> = second.iter().copied().collect();
            let naive: Vec<(u32, u32, u32)> = first
                .iter()
                .filter_map(|(key, count1)| {
                    second_counts
                        .get(key)
                        .map(|count2| (*key, *count1, *count2))
                })
                .collect();
            // The merge, including its galloping path for skewed sizes.
            let mut merged = Vec::new();
            for_each_common(
                &first,
                &second,
                |(key, _)| *key,
                |(key, count1), (_, count2)| {
                    merged.push((*key, *count1, *count2));
                    true
                },
            );
            assert_eq!(merged, naive);
            let ids1: Vec<u32> = first.iter().map(|(key, _)| *key).collect();
            let ids2: Vec<u32> = second.iter().map(|(key, _)| *key).collect();
            assert_eq!(sorted_intersection_count(&ids1, &ids2), naive.len());
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 was detected above.
                let count = unsafe { sorted_intersection_count_avx2(&ids1, &ids2) };
                assert_eq!(count, naive.len());
                let full: u64 = naive
                    .iter()
                    .map(|(_, count1, count2)| u64::from((*count1).min(*count2)))
                    .sum();
                // SAFETY: AVX2 was detected above.
                assert_eq!(
                    unsafe { gram_min_sum_avx2(&first, &second, u64::MAX) },
                    full
                );
                let stop_at = rng.below(full as usize + 2) as u64;
                // SAFETY: AVX2 was detected above.
                let partial = unsafe { gram_min_sum_avx2(&first, &second, stop_at) };
                if full < stop_at {
                    assert_eq!(partial, full);
                } else {
                    assert!(
                        stop_at <= partial && partial <= full,
                        "{stop_at} {partial} {full}"
                    );
                }
            }
        }
    }

    /// The galloping lookup `GramScan` replaced; the reference in its test.
    struct GramCursor<'a> {
        grams: &'a [(u32, u32)],
        next: usize,
    }

    impl GramCursor<'_> {
        fn count(&mut self, key: u32) -> u32 {
            let rest = &self.grams[self.next..];
            match gallop(rest, key, |(gram, _)| *gram) {
                Ok(offset) => {
                    self.next += offset + 1;
                    rest[offset].1
                }
                Err(offset) => {
                    self.next += offset;
                    0
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn gram_scans_match_galloping_lookups() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = Lcg(31);
        for round in 0..5_000 {
            // Odd rounds spread keys over the whole u32 range, so the scan's
            // biased signed compare sees keys on both sides of 2^31.
            let stride = if round % 2 == 0 { 1 } else { 800_000 };
            let universe = 1 + rng.below(5_000);
            let spread = |grams: Vec<(u32, u32)>| -> Vec<(u32, u32)> {
                grams
                    .into_iter()
                    .map(|(key, count)| (key * stride, count))
                    .collect()
            };
            let grams = spread(random_grams(&mut rng, universe, 400));
            let mut queries: Vec<u32> = grams
                .iter()
                .filter(|_| rng.below(3) == 0)
                .map(|(key, _)| *key)
                .collect();
            let misses = rng.below(60);
            queries.extend((0..misses).map(|_| rng.below(universe) as u32 * stride));
            queries.sort_unstable();
            queries.dedup();
            let mut scan = GramScan {
                grams: &grams,
                next: 0,
            };
            let mut cursor = GramCursor {
                grams: &grams,
                next: 0,
            };
            for key in queries {
                // SAFETY: AVX2 was detected above.
                let scanned = unsafe { scan.count(key) };
                assert_eq!(scanned, cursor.count(key), "round {round} key {key}");
                assert_eq!(scan.next, cursor.next, "round {round} key {key}");
            }
        }
    }

    #[test]
    fn simd_gram_jaccard_matches_the_scalar_merge() {
        let mut rng = Lcg(29);
        // Own grams are a sub-counter of their paper's grams.
        let own_of = |rng: &mut Lcg, grams: &[(u32, u32)]| -> Vec<(u32, u32)> {
            let mut own = Vec::new();
            for (key, count) in grams {
                if rng.below(6) == 0 {
                    own.push((*key, 1 + rng.below(*count as usize) as u32));
                }
            }
            own
        };
        let paper = |grams: Vec<(u32, u32)>| {
            let gram_total = grams.iter().map(|(_, count)| *count).sum();
            PaperCoauthors {
                grams,
                gram_total,
                ..PaperCoauthors::default()
            }
        };
        let mut saturated = 0;
        for round in 0..20_000 {
            let universe = 1 + rng.below(4_000);
            let scale = if round % 2 == 0 { 40 } else { 1 };
            let mut first = random_grams(&mut rng, universe, 1_500);
            let mut second = random_grams(&mut rng, universe, 1_500);
            for (_, count) in first.iter_mut().chain(second.iter_mut()) {
                *count *= scale;
            }
            let (own1, own2) = (own_of(&mut rng, &first), own_of(&mut rng, &second));
            let with_prefix = round % 3 == 0;
            let (paper1, paper2) = if with_prefix {
                (
                    paper_with_grams(first, true),
                    paper_with_grams(second, true),
                )
            } else {
                (paper(first), paper(second))
            };
            let simd = removed_gram_jaccard_with(&paper1, &own1, &paper2, &own2, true);
            let scalar = removed_gram_jaccard_with(&paper1, &own1, &paper2, &own2, false);
            assert_eq!(simd.to_bits(), scalar.to_bits(), "round {round}");
            saturated += usize::from(simd == 1.0);
        }
        assert!(saturated > 1_000, "{saturated}");
    }

    fn paper_with_grams(grams: Vec<(u32, u32)>, with_prefix: bool) -> PaperCoauthors {
        PaperCoauthors {
            dense_prefix: with_prefix.then(|| dense_gram_prefix(&grams)).flatten(),
            gram_total: grams.iter().map(|(_, count)| *count).sum(),
            grams,
            ..PaperCoauthors::default()
        }
    }

    fn assert_gram_parity(
        paper1: &PaperCoauthors,
        own1: &[(u32, u32)],
        paper2: &PaperCoauthors,
        own2: &[(u32, u32)],
        expected: f64,
    ) {
        let scalar = removed_gram_jaccard_with(paper1, own1, paper2, own2, false);
        let simd = removed_gram_jaccard_with(paper1, own1, paper2, own2, true);
        assert_eq!(scalar.to_bits(), expected.to_bits());
        assert_eq!(simd.to_bits(), scalar.to_bits());
    }

    #[test]
    fn paper_build_stores_only_eligible_dense_prefixes() {
        let build = |ranked: bool, occurrences, count| {
            let mut entries: Vec<_> = (0..occurrences).map(|rank| (rank, 1)).collect();
            entries[DENSE_PREFIX_LEN - 1].1 = count;
            entries[DENSE_PREFIX_LEN].1 = 65_536;
            let names = NameGrams {
                offsets: vec![0, occurrences],
                entries,
                ranked: ranked.then_some(occurrences as usize),
            };
            let allocated = std::sync::atomic::AtomicBool::new(false);
            let paper = PaperEntry::build("1", vec![(0, 0)], &[0], &names, &allocated);
            clear_dense_gram_counts_current_thread();
            paper.unwrap().coauthors
        };
        let big = DENSE_GRAM_SUM_MIN_OCCURRENCES as u32;
        let eligible = build(true, big, 65_535);
        #[cfg(target_arch = "x86_64")]
        let expects_dense_prefix = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let expects_dense_prefix = false;
        if expects_dense_prefix {
            assert_eq!(eligible.dense_prefix.as_ref().unwrap()[255], 65_535);
        } else {
            assert!(eligible.dense_prefix.is_none());
        }
        assert_eq!(eligible.grams[256], (256, 65_536));
        let overflow = build(true, big, 65_536);
        assert!(overflow.dense_prefix.is_none());
        assert!(build(false, big, 65_535).dense_prefix.is_none());
        assert!(build(true, big - 1, 65_535).dense_prefix.is_none());
        // An overflowing paper still participates in the exact merge.
        let own = &[(255, 65_535), (256, 65_536)];
        assert_gram_parity(&eligible, own, &overflow, own, 4094.0 / 4095.0);
    }

    #[test]
    fn dense_prefix_sums_full_unsigned_counts_above_u16() {
        let paper1 = paper_with_grams(vec![(0, 65_535), (255, 65_535), (256, 65_536)], true);
        let paper2 = paper_with_grams(vec![(0, 65_535), (255, 65_534), (256, 25)], true);
        let own1 = &[(256, 65_536)];
        let own2 = &[(255, 5_000)];
        assert_gram_parity(&paper1, own1, &paper2, own2, 1.0);
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected above.
            let sum = unsafe {
                dense_prefix_min_sum_avx2(
                    paper1.dense_prefix.as_deref().unwrap(),
                    paper2.dense_prefix.as_deref().unwrap(),
                )
            };
            assert_eq!(sum, 131_069);
        }
        // Discriminate unsigned _mm256_min_epu16 from signed _mm256_min_epi16:
        // values >= 32,768 wrap negative under signed compare and would flip the minimum.
        let high = paper_with_grams(vec![(0, 65_535), (1, 40_000)], true);
        let low = paper_with_grams(vec![(0, 1), (1, 100)], true);
        assert_gram_parity(&high, &[], &low, &[], 101.0 / 5000.0);
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected above.
            let sum = unsafe {
                dense_prefix_min_sum_avx2(
                    high.dense_prefix.as_deref().unwrap(),
                    low.dense_prefix.as_deref().unwrap(),
                )
            };
            assert_eq!(sum, 101);
        }
    }

    #[test]
    fn dense_prefix_preserves_the_saturation_boundary() {
        let own1 = &[(1, 40)];
        let own2 = &[(255, 35)];
        for (shared, expected) in [(5_074, 4999.0 / 5000.0), (5_075, 1.0), (5_076, 1.0)] {
            let common = [(1, 100), (127, shared - 200), (255, 100)];
            let mut grams1 = common.to_vec();
            grams1.push((256, 100));
            let mut grams2 = common.to_vec();
            grams2.push((257, 100));
            let (paper1, paper2) = (
                paper_with_grams(grams1, true),
                paper_with_grams(grams2, true),
            );
            assert_gram_parity(&paper1, own1, &paper2, own2, expected);
        }
    }

    #[test]
    fn dense_prefix_fallback_subtracts_own_grams_across_the_boundary() {
        let paper = paper_with_grams((250..266).map(|key| (key, 400)).collect(), true);
        let own1 = &[(255, 395), (256, 400), (257, 300)];
        let own2 = &[(254, 395), (255, 200), (258, 200)];
        assert_gram_parity(&paper, own1, &paper, own2, 4710.0 / 5000.0);
        assert_gram_parity(&paper, &paper.grams, &paper, own2, f64::NAN);
        let mut mixed = paper.clone();
        mixed.dense_prefix = None;
        assert_gram_parity(&mixed, own1, &paper, own2, 4710.0 / 5000.0);
    }

    #[test]
    fn gram_block_skips_keep_matches_in_skewed_lists() {
        for small_len in [8, 17, 24, 32] {
            for large_len in [1_000, 3_001, 15_000] {
                let large = paper_with_grams((0..large_len).map(|i| (2 * i, 2)).collect(), false);
                for (offset, parity) in [
                    (0, 0),
                    (large_len / 2, 0),
                    (large_len - small_len, 0),
                    (0, 1),
                    (large_len + 5, 0),
                ] {
                    let small = paper_with_grams(
                        (offset..offset + small_len)
                            .map(|i| (2 * i + parity, 3))
                            .collect(),
                        false,
                    );
                    let shared = if parity == 0 && offset < large_len {
                        2 * small_len
                    } else {
                        0
                    };
                    let expected = f64::from(shared)
                        / f64::from((large.gram_total + small.gram_total - shared).min(5000));
                    assert_gram_parity(&small, &[], &large, &[], expected);
                    assert_gram_parity(&large, &[], &small, &[], expected);
                    #[cfg(target_arch = "x86_64")]
                    if std::arch::is_x86_feature_detected!("avx2") {
                        // SAFETY: AVX2 was detected above.
                        let (forward, reverse) = unsafe {
                            (
                                gram_min_sum_avx2(&small.grams, &large.grams, u64::MAX),
                                gram_min_sum_avx2(&large.grams, &small.grams, u64::MAX),
                            )
                        };
                        assert_eq!((forward, reverse), (u64::from(shared), u64::from(shared)));
                    }
                }
            }
        }
    }

    #[test]
    fn saturated_gram_similarity_is_exactly_one() {
        // Two papers whose shared gram mass passes the cap long before the end.
        let grams = |scale: u32| -> Vec<(u32, u32)> {
            (0..2_000u32)
                .map(|key| (key * 3 + 1, scale + key % 7))
                .collect()
        };
        let paper = |scale: u32| {
            let grams = grams(scale);
            let gram_total = grams.iter().map(|(_, count)| *count).sum();
            PaperCoauthors {
                grams,
                gram_total,
                ..PaperCoauthors::default()
            }
        };
        let (paper1, paper2) = (paper(40), paper(55));
        let own: Vec<(u32, u32)> = vec![(1, 2), (4, 1), (5_998, 3)];
        assert_eq!(removed_gram_jaccard(&paper1, &own, &paper2, &[]), 1.0);
        // Below the cap the merge runs to the end and matches the formula.
        let small = |scale: u32| {
            let grams: Vec<(u32, u32)> = grams(scale).into_iter().take(40).collect();
            let gram_total = grams.iter().map(|(_, count)| *count).sum();
            PaperCoauthors {
                grams,
                gram_total,
                ..PaperCoauthors::default()
            }
        };
        let (small1, small2) = (small(2), small(3));
        let intersection: u32 = small1
            .grams
            .iter()
            .zip(&small2.grams)
            .map(|((_, count1), (_, count2))| (*count1).min(*count2))
            .sum();
        let union = small1.gram_total + small2.gram_total - intersection;
        assert_eq!(
            removed_gram_jaccard(&small1, &[], &small2, &[]),
            f64::from(intersection) / f64::from(union)
        );
    }

    #[test]
    fn pair_features_match_per_signature_records_bit_for_bit() {
        assert_matches_reference(300, 1, true);
        assert_matches_reference(300, 1, false);
    }

    #[test]
    fn giant_paper_pair_features_match_per_signature_records_bit_for_bit() {
        assert_matches_reference(3000, 97, true);
    }

    #[test]
    fn same_paper_pairs_exclude_both_own_authors() {
        let papers = [(
            "p".to_string(),
            vec![
                (0, "anna li".to_string()),
                (1, "bo li".to_string()),
                (2, "anna li".to_string()),
                (3, "maria garcia".to_string()),
            ],
        )];
        let tables = CoauthorTables::build(
            papers
                .iter()
                .map(|(paper_id, authors)| (paper_id, authors.as_slice())),
            true,
        )
        .expect("paper builds");
        let records: Vec<_> = (0..4)
            .map(|position| tables.signature("p", position))
            .collect();
        let (paper_coauthors, name_grams) = tables.into_parts();
        let paper = &paper_coauthors["p"];
        for first in 0..4 {
            for second in 0..4 {
                let features = coauthor_pair_features(
                    paper,
                    &records[first],
                    paper,
                    &records[second],
                    &name_grams,
                    true,
                );
                let expected = reference_features(
                    &reference_coauthors(&papers[0].1, first as i64, true),
                    &reference_coauthors(&papers[0].1, second as i64, true),
                );
                assert_eq!(
                    [
                        features.block_overlap.to_bits(),
                        features.gram_similarity.to_bits(),
                        features.name_match.to_bits()
                    ],
                    expected
                );
            }
        }
        // "anna li" appears twice, so neither of its signatures removes the name.
        assert_eq!(records[0].removed_name, None);
        assert_eq!(records[1].removed_name, records[1].own_name);
    }

    /// Normalized author names hold only `[a-z ]`, so every gram is in
    /// `[a-z]{2,4}`. FNV-1a keyed the per-signature counters; it has no
    /// collision on that domain, so those counters kept one entry per distinct
    /// gram, exactly like the injective `gram_key`.
    #[test]
    fn fnv_gram_keys_have_no_collisions_on_letter_grams() {
        fn visit(gram: &mut Vec<u8>, hashes: &mut HashSet<u64>, keys: &mut HashSet<u32>) {
            if gram.len() >= 2 {
                assert!(hashes.insert(fnv64(gram)), "FNV collision at {gram:?}");
                assert!(
                    keys.insert(gram_key(gram)),
                    "gram_key collision at {gram:?}"
                );
            }
            if gram.len() == 4 {
                return;
            }
            for letter in b'a'..=b'z' {
                gram.push(letter);
                visit(gram, hashes, keys);
                gram.pop();
            }
        }
        let (mut hashes, mut keys) = (HashSet::default(), HashSet::default());
        visit(&mut Vec::with_capacity(4), &mut hashes, &mut keys);
        assert_eq!(
            hashes.len(),
            26usize.pow(2) + 26usize.pow(3) + 26usize.pow(4)
        );
        assert_eq!(keys.len(), hashes.len());
        // gram_index maps the keys one to one onto 0..GRAM_SPACE.
        let mut indices: Vec<usize> = keys.iter().map(|key| gram_index(*key)).collect();
        indices.sort_unstable();
        assert_eq!(indices, (0..GRAM_SPACE).collect::<Vec<_>>());
    }

    #[test]
    fn blank_coauthor_names_are_coauthors_without_ngrams() {
        let papers = [
            (
                "p1".to_string(),
                vec![(0, "alice smith".to_string()), (1, String::new())],
            ),
            (
                "p2".to_string(),
                vec![(0, "bob jones".to_string()), (1, String::new())],
            ),
        ];
        let tables = CoauthorTables::build(
            papers
                .iter()
                .map(|(paper_id, authors)| (paper_id, authors.as_slice())),
            true,
        )
        .expect("papers build");
        let (first, second) = (tables.signature("p1", 0), tables.signature("p2", 0));
        let (paper_coauthors, name_grams) = tables.into_parts();
        let features = coauthor_pair_features(
            &paper_coauthors["p1"],
            &first,
            &paper_coauthors["p2"],
            &second,
            &name_grams,
            true,
        );
        // Both coauthor sets are {""} and both block sets {""}; "" has no n-grams.
        assert_eq!(features.name_match, 1.0);
        assert_eq!(features.block_overlap, 1.0);
        assert!(features.gram_similarity.is_nan());
    }

    #[test]
    fn gram_rank_order_does_not_change_coauthor_features() {
        // Unrelated big papers change every gram's rank but no small paper's features.
        let mut rng = Lcg(41);
        let mut name = |rng: &mut Lcg| -> String {
            let word = |rng: &mut Lcg| -> String {
                (0..2 + rng.below(8))
                    .map(|_| char::from(b'a' + rng.below(26) as u8))
                    .collect()
            };
            format!("{} {}", word(rng), word(rng))
        };
        let small: Vec<(String, Vec<(i64, String)>)> = (0..40)
            .map(|paper| {
                let authors = (0..1 + rng.below(30))
                    .map(|position| (position as i64, name(&mut rng)))
                    .collect();
                (format!("p{paper}"), authors)
            })
            .collect();
        let big: Vec<(String, Vec<(i64, String)>)> = (0..RANKED_GRAMS_MIN_BIG_PAPERS)
            .map(|paper| {
                let authors = (0..300)
                    .map(|position| (position, name(&mut rng)))
                    .collect();
                (format!("big{paper}"), authors)
            })
            .collect();
        let features = |papers: &[&(String, Vec<(i64, String)>)]| -> (Vec<u64>, Option<usize>) {
            let tables = CoauthorTables::build(
                papers
                    .iter()
                    .map(|(paper_id, authors)| (paper_id, authors.as_slice())),
                true,
            )
            .expect("papers build");
            let signatures: Vec<SignatureCoauthors> = small
                .iter()
                .map(|(paper_id, _)| tables.signature(paper_id, 0))
                .collect();
            let (paper_coauthors, name_grams) = tables.into_parts();
            let ranked = name_grams.ranked;
            let mut values = Vec::new();
            for (first, (first_id, _)) in small.iter().enumerate() {
                for (second, (second_id, _)) in small.iter().enumerate() {
                    let pair = coauthor_pair_features(
                        &paper_coauthors[first_id],
                        &signatures[first],
                        &paper_coauthors[second_id],
                        &signatures[second],
                        &name_grams,
                        true,
                    );
                    values.push(pair.gram_similarity.to_bits());
                }
            }
            (values, ranked)
        };
        let index_order: Vec<_> = small.iter().collect();
        let mut frequency_order = index_order.clone();
        frequency_order.extend(&big);
        let ((by_index, index_ranked), (by_frequency, frequency_ranked)) =
            (features(&index_order), features(&frequency_order));
        // The big papers switch the build from gram indices to frequency ranks.
        assert_eq!(index_ranked, None);
        assert!(frequency_ranked.is_some_and(|ranked| ranked < GRAM_SPACE));
        assert_eq!(by_index, by_frequency);
    }

    #[test]
    fn name_grams_match_between_serial_and_parallel_builds() {
        let names = ["abcdefghijklmnopqrstuvwxyz", "anna smith"];
        let gram_count = name_grams(names[0]).unwrap().len() + name_grams(names[1]).unwrap().len();
        let paper_id = String::from("big");
        let authors: Vec<_> = (0..DENSE_GRAM_SUM_MIN_OCCURRENCES.div_ceil(gram_count) * 2)
            .map(|position| (position as i64, (position % 2) as u32))
            .collect();
        let papers = vec![(&paper_id, authors); RANKED_GRAMS_MIN_BIG_PAPERS];

        for names in [
            names.to_vec(),
            names.repeat(GRAM_SPACE.div_ceil(gram_count)),
        ] {
            let serial = NameGrams::build(&names, &papers, false).unwrap();
            let parallel = NameGrams::build(&names, &papers, true).unwrap();
            assert!(serial.ranked.is_some());
            assert_eq!(serial.offsets, parallel.offsets);
            assert_eq!(serial.entries, parallel.entries);
            assert_eq!(serial.ranked, parallel.ranked);
        }
    }

    #[test]
    fn serial_build_releases_dense_gram_counts_on_success_and_error() {
        let name = "abcdefghijklmnopqrstuvwxyz".to_owned();
        let gram_count = name_grams(&name).unwrap().len();
        let authors: Vec<_> = (0..DENSE_GRAM_SUM_MIN_OCCURRENCES.div_ceil(gram_count))
            .map(|position| (position as i64, name.clone()))
            .collect();
        let paper_ids: Vec<_> = (0..RANKED_GRAMS_MIN_BIG_PAPERS)
            .map(|id| id.to_string())
            .collect();
        let mut papers: Vec<_> = paper_ids
            .iter()
            .map(|id| (id, authors.as_slice()))
            .collect();
        let duplicate_id = String::from("duplicate");
        let duplicate_authors = [(0, name.clone()), (0, name)];
        assert!(papers.len() * authors.len() + duplicate_authors.len() < 4096);

        let tables = CoauthorTables::build(papers.iter().copied(), true).unwrap();
        assert_eq!(tables.name_grams.ranked, Some(gram_count));
        DENSE_GRAM_COUNTS.with(|counts| assert_eq!(counts.borrow().capacity(), 0));

        papers.push((&duplicate_id, &duplicate_authors));
        assert!(CoauthorTables::build(papers, true).is_err());
        DENSE_GRAM_COUNTS.with(|counts| assert_eq!(counts.borrow().capacity(), 0));
    }

    #[test]
    fn sparse_gram_ranks_match_the_dense_tables() {
        let names: Vec<String> = (0..300)
            .map(|index| {
                let first = ["anna", "li", "wei", "jose", "maria", "ng"][index % 6];
                let last = ["smith", "zhang", "garcia", "o", "kowalski"][index % 5];
                format!("{first} {last}{}", "abc".repeat(index % 4))
            })
            .collect();
        let per_name: Vec<Vec<(u32, u32)>> = names
            .iter()
            .map(|name| name_grams(name).expect("normalized name"))
            .collect();
        let entries = per_name.iter().map(Vec::len).sum();
        let ((sparse, sparse_ranked), (dense, dense_ranked)) = (
            sparse_gram_ranks(&per_name),
            dense_gram_ranks(&per_name, entries, true),
        );
        assert_eq!(sparse_ranked, dense_ranked);
        for (key, _) in per_name.iter().flatten() {
            assert!((sparse[gram_index(*key)] as usize) < sparse_ranked);
            assert_eq!(sparse[gram_index(*key)], dense[gram_index(*key)]);
        }
    }

    #[test]
    fn raw_names_that_normalize_identically_share_an_id() {
        let paper = "p".to_owned();
        let authors = [
            (0, "ALICE-1".to_owned()),
            (1, "alice".to_owned()),
            (2, "Bob O'Neil".to_owned()),
        ];
        for with_grams in [false, true] {
            let tables =
                CoauthorTables::build_raw([(&paper, authors.as_slice())], with_grams).unwrap();
            let alice_upper = tables.signature(&paper, 0);
            let alice_lower = tables.signature(&paper, 1);
            assert_eq!(alice_upper.own_name, alice_lower.own_name);
            assert_eq!(alice_upper.removed_name, None);
            assert_eq!(alice_upper.removed_block, None);
            let bob = tables.signature(&paper, 2);
            assert_ne!(bob.own_name, alice_upper.own_name);
            assert_eq!(bob.removed_name, bob.own_name);
        }
    }

    #[test]
    fn name_grams_reject_unnormalized_names() {
        assert!(name_grams("anna li").is_ok());
        assert!(name_grams("Anna").is_err());
        assert!(name_grams("an\u{00e9}").is_err());
    }
}
