//! Paper counters with dense `u32` ids in place of 64-bit key hashes.
//!
//! A featurizer compares title and venue counters of many paper pairs. Its
//! [`DenseIds`] give each distinct hash of one counter field its rank among
//! them, so ids keep the hashes' order and equality. Every comparison that
//! `counter_jaccard_data` makes on hashes therefore has the same outcome on
//! ids, and [`dense_counter_jaccard`] returns the same bits. Ids halve the key
//! memory and let AVX2 compare eight keys per register instead of four.

use rayon::prelude::*;

use crate::CounterData;

/// Counter entries with sorted dense ids, as [`CounterData`] holds hashes.
///
/// Both arrays are padded to whole blocks of [`DENSE_BLOCK`] with id
/// [`PAD_ID`] and count 0. No counter has that id, and a padded entry adds
/// `min(0, count) = 0` wherever it matches, so blocks need no partial tail.
#[derive(Clone, Debug)]
pub(crate) struct DenseCounter {
    /// Padded ids, followed by the same number of padded counts.
    entries: Box<[u32]>,
    /// Entries before the padding.
    len: usize,
    sum: f32,
    /// [`CounterData`]'s `simd` flag: ids strictly increase, every count is
    /// below 2^24, and the sum is below 2^30.
    simd: bool,
}

impl DenseCounter {
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn ids(&self) -> &[u32] {
        &self.padded_ids()[..self.len]
    }

    fn counts(&self) -> &[u32] {
        &self.padded_counts()[..self.len]
    }

    fn padded_ids(&self) -> &[u32] {
        &self.entries[..self.entries.len() / 2]
    }

    fn padded_counts(&self) -> &[u32] {
        &self.entries[self.entries.len() / 2..]
    }
}

/// Entries compared per side per step by `dense_min_sum_avx2`.
const DENSE_BLOCK: usize = 8;

/// Id of padding entries; real ids stay below it.
const PAD_ID: u32 = u32::MAX;

/// Ranks of the distinct hashes of one counter field.
pub(crate) struct DenseIds {
    /// Distinct hashes in increasing order; a hash's id is its index.
    hashes: Vec<u64>,
    /// `directory[p]` is the first index whose hash's top bits are at least
    /// `p`, so a lookup searches only one bucket of about one entry.
    directory: Vec<u32>,
    shift: u32,
}

/// Hashes a fold collects before it sorts and dedups them in place.
const COMPACT_HASHES: usize = 1 << 20;

/// Sorts and dedups `hashes` in place.
fn compact(hashes: &mut Vec<u64>) {
    hashes.sort_unstable();
    hashes.dedup();
}

/// The sorted union of two sorted, distinct lists.
fn merge_distinct(left: Vec<u64>, right: Vec<u64>) -> Vec<u64> {
    if left.is_empty() {
        return right;
    }
    if right.is_empty() {
        return left;
    }
    let mut merged = Vec::with_capacity(left.len() + right.len());
    let (mut i, mut j) = (0, 0);
    while i < left.len() && j < right.len() {
        let (a, b) = (left[i], right[j]);
        merged.push(a.min(b));
        i += usize::from(a <= b);
        j += usize::from(b <= a);
    }
    merged.extend_from_slice(&left[i..]);
    merged.extend_from_slice(&right[j..]);
    merged
}

impl DenseIds {
    /// Ids for every hash of `counters`. Fails when the distinct hashes
    /// exceed the `u32` id space.
    pub(crate) fn build<'a>(
        counters: impl ParallelIterator<Item = &'a CounterData>,
    ) -> Result<Self, String> {
        let hashes = counters
            .fold(Vec::new, |mut hashes: Vec<u64>, counter| {
                hashes.extend_from_slice(&counter.keys);
                if hashes.len() >= COMPACT_HASHES {
                    compact(&mut hashes);
                }
                hashes
            })
            .map(|mut hashes| {
                compact(&mut hashes);
                hashes
            })
            .reduce(Vec::new, merge_distinct);
        Self::from_sorted_hashes(hashes)
    }

    pub(crate) fn build_serial<'a>(
        counters: impl Iterator<Item = &'a CounterData>,
    ) -> Result<Self, String> {
        let mut hashes = Vec::new();
        for counter in counters {
            hashes.extend_from_slice(&counter.keys);
        }
        compact(&mut hashes);
        Self::from_sorted_hashes(hashes)
    }

    fn from_sorted_hashes(hashes: Vec<u64>) -> Result<Self, String> {
        let count = u32::try_from(hashes.len())
            .ok()
            .filter(|count| *count < PAD_ID)
            .ok_or_else(|| format!("{} distinct counter keys exceed u32 ids", hashes.len()))?;
        // About one hash per bucket; FNV hashes spread over the top bits.
        let bits = (u32::BITS - count.leading_zeros()).clamp(1, 24);
        let shift = u64::BITS - bits;
        let mut directory = vec![0u32; (1usize << bits) + 1];
        let mut next = 0usize;
        for (bucket, start) in directory.iter_mut().enumerate() {
            while next < hashes.len() && ((hashes[next] >> shift) as usize) < bucket {
                next += 1;
            }
            *start = next as u32;
        }
        Ok(Self {
            hashes,
            directory,
            shift,
        })
    }

    fn id(&self, hash: u64) -> u32 {
        let bucket = (hash >> self.shift) as usize;
        let (start, end) = (
            self.directory[bucket] as usize,
            self.directory[bucket + 1] as usize,
        );
        if start < end && self.hashes[start] == hash {
            return start as u32;
        }
        let offset = self.hashes[start..end]
            .binary_search(&hash)
            .expect("every hash of a counter the ids were built from has an id");
        (start + offset) as u32
    }

    /// `counter` with ids for hashes. `counter` must be one of the counters
    /// these ids were built from.
    pub(crate) fn dense(&self, counter: CounterData) -> DenseCounter {
        debug_assert!(counter
            .values
            .iter()
            .all(|value| (*value as u32) as f32 == *value));
        let len = counter.len();
        let padded = len.next_multiple_of(DENSE_BLOCK);
        let mut entries = Vec::with_capacity(2 * padded);
        entries.extend(counter.keys.iter().map(|hash| self.id(*hash)));
        entries.resize(padded, PAD_ID);
        entries.extend(counter.values.iter().map(|value| *value as u32));
        entries.resize(2 * padded, 0);
        DenseCounter {
            entries: entries.into_boxed_slice(),
            len,
            sum: counter.sum,
            simd: counter.simd,
        }
    }
}

/// Sum of the smaller count over the ids two non-empty counters share, for
/// counters whose `simd` flag holds.
///
/// Eight ids per side are compared all against all per step, over whole
/// padded blocks. Real ids are distinct within each counter and below the
/// padding's, so each shared real id adds once, padding adds 0, and integer
/// counts sum exactly in any order. Lanes cannot overflow: each adds at most
/// one counter's sum, which is below 2^30.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dense_min_sum_avx2(a: &DenseCounter, b: &DenseCounter) -> u64 {
    use std::arch::x86_64::*;
    let (a_ids, a_counts) = (a.padded_ids(), a.padded_counts());
    let (b_ids, b_counts) = (b.padded_ids(), b.padded_counts());
    let (na, nb) = (a_ids.len(), b_ids.len());
    let (mut i, mut j) = (0usize, 0usize);
    let mut sums = _mm256_setzero_si256();
    // Checks that skip non-overlapping blocks mispredicted on similar
    // counters and cost more than the compares they saved.
    while i < na && j < nb {
        let ids = _mm256_loadu_si256(a_ids.as_ptr().add(i) as *const __m256i);
        let counts = _mm256_loadu_si256(a_counts.as_ptr().add(i) as *const __m256i);
        // Broadcast each of the other side's entries from memory: a load, no shuffle.
        for offset in j..j + DENSE_BLOCK {
            let equal =
                _mm256_cmpeq_epi32(ids, _mm256_set1_epi32(*b_ids.get_unchecked(offset) as i32));
            let smaller = _mm256_min_epu32(
                counts,
                _mm256_set1_epi32(*b_counts.get_unchecked(offset) as i32),
            );
            sums = _mm256_add_epi32(sums, _mm256_and_si256(equal, smaller));
        }
        let a_last = *a_ids.get_unchecked(i + DENSE_BLOCK - 1);
        let b_last = *b_ids.get_unchecked(j + DENSE_BLOCK - 1);
        i += DENSE_BLOCK * usize::from(a_last <= b_last);
        j += DENSE_BLOCK * usize::from(b_last <= a_last);
    }
    let mut lanes = [0u32; DENSE_BLOCK];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, sums);
    lanes.iter().map(|lane| u64::from(*lane)).sum()
}

/// `counter_jaccard_data` with an infinite `denom_max`, over dense counters:
/// equal bits for the counters the ids were built from.
pub(crate) fn dense_counter_jaccard(
    counter1: &Option<DenseCounter>,
    counter2: &Option<DenseCounter>,
) -> f64 {
    let (Some(c1), Some(c2)) = (counter1.as_ref(), counter2.as_ref()) else {
        return f64::NAN;
    };
    if c1.is_empty() || c2.is_empty() {
        return f64::NAN;
    }
    let (small, large) = if c1.len() <= c2.len() {
        (c1, c2)
    } else {
        (c2, c1)
    };
    let merge = large.len() < small.len().saturating_mul(4);
    // Counts are integers below 2^24 and sums below 2^30 when both `simd`
    // flags hold, so every path's f64 sum is the exact integer, whatever the
    // path or order.
    #[cfg(target_arch = "x86_64")]
    let simd_sum = (merge && c1.simd && c2.simd && std::arch::is_x86_feature_detected!("avx2"))
        // SAFETY: AVX2 was detected in the condition.
        .then(|| unsafe { dense_min_sum_avx2(c1, c2) });
    #[cfg(not(target_arch = "x86_64"))]
    let simd_sum: Option<u64> = None;
    let mut intersection = 0.0f64;
    if let Some(sum) = simd_sum {
        intersection = sum as f64;
    } else if merge {
        let (mut small_idx, mut large_idx) = (0usize, 0usize);
        while small_idx < small.len() && large_idx < large.len() {
            let (small_id, large_id) = (small.ids()[small_idx], large.ids()[large_idx]);
            if small_id == large_id {
                intersection +=
                    (small.counts()[small_idx] as f32).min(large.counts()[large_idx] as f32) as f64;
            }
            // Advance without an id-dependent branch; equal ids move both,
            // so the sum keeps its order.
            small_idx += usize::from(small_id <= large_id);
            large_idx += usize::from(large_id <= small_id);
        }
    } else {
        for (id, count) in small.ids().iter().zip(small.counts()) {
            if let Ok(idx) = large.ids().binary_search(id) {
                intersection += (*count as f32).min(large.counts()[idx] as f32) as f64;
            }
        }
    }
    let union = c1.sum as f64 + c2.sum as f64 - intersection;
    if union == 0.0 {
        return f64::NAN;
    }
    let score = intersection / union;
    if score > 1.0 {
        1.0
    } else {
        score
    }
}

#[cfg(test)]
mod tests {
    use super::{dense_counter_jaccard, DenseIds, PAD_ID};
    use crate::features::counter_jaccard_data;
    use crate::CounterData;
    use rayon::prelude::*;

    /// Small deterministic xorshift generator.
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, bound: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % bound
        }
    }

    /// A counter over `pool` hashes. Rare duplicate hashes and huge counts
    /// clear the `simd` flag, as hash collisions and long texts would.
    fn random_counter(rng: &mut Rng, pool: &[u64], size: usize) -> CounterData {
        let mut entries: Vec<(u64, f32)> = (0..size)
            .map(|_| {
                let count = match rng.below(50) {
                    0 => 16_777_216.0 + 2.0 * rng.below(1000) as f32,
                    1..=5 => 1.0 + rng.below(40) as f32,
                    _ => 1.0 + rng.below(3) as f32,
                };
                (pool[rng.below(pool.len() as u64) as usize], count)
            })
            .collect();
        entries.sort_by_key(|entry| entry.0);
        if rng.below(4) != 0 {
            entries.dedup_by_key(|entry| entry.0);
        }
        let sum = entries.iter().map(|entry| entry.1).sum();
        CounterData::new(entries, sum)
    }

    #[test]
    fn dense_jaccard_matches_hash_jaccard_bits() {
        let mut rng = Rng(0xD3E5_C0DE_0000_0001);
        // Hashes with shared top bits stress the directory's buckets.
        let pool: Vec<u64> = (0..3000)
            .map(|index| match index % 3 {
                0 => rng.below(u64::MAX),
                1 => 0xFFFF_0000_0000_0000 | rng.below(1 << 20),
                _ => rng.below(64),
            })
            .collect();
        let sizes = [1, 2, 7, 8, 9, 15, 16, 17, 40, 64, 150, 300, 1100];
        let counters: Vec<Option<CounterData>> = (0..400)
            .map(|index| match index % 37 {
                0 => None,
                1 => Some(CounterData::new(Vec::new(), 0.0)),
                _ => Some(random_counter(&mut rng, &pool, sizes[index % sizes.len()])),
            })
            .collect();
        let ids =
            DenseIds::build(counters.par_iter().filter_map(Option::as_ref)).expect("ids fit u32");
        let dense: Vec<_> = counters
            .iter()
            .map(|counter| counter.clone().map(|counter| ids.dense(counter)))
            .collect();
        let (mut mixed, mut positive) = (0, 0);
        for (first, dense_first) in counters.iter().zip(&dense) {
            for (second, dense_second) in counters.iter().zip(&dense) {
                let expected = counter_jaccard_data(first, second, f64::INFINITY);
                let actual = dense_counter_jaccard(dense_first, dense_second);
                assert_eq!(actual.to_bits(), expected.to_bits());
                positive += usize::from(expected > 0.0);
                mixed += usize::from(
                    first.as_ref().is_some_and(|c| c.simd)
                        && second.as_ref().is_some_and(|c| !c.simd && !c.is_empty()),
                );
            }
        }
        assert!(positive > 1000 && mixed > 1000, "{positive} {mixed}");
    }

    #[test]
    fn dense_ids_keep_hash_order() {
        let counters = [
            CounterData::new(vec![(5, 1.0), (u64::MAX, 2.0)], 3.0),
            CounterData::new(vec![(0, 1.0), (5, 1.0), (1 << 63, 1.0)], 3.0),
        ];
        let ids = DenseIds::build(counters.par_iter()).expect("ids fit u32");
        let dense: Vec<_> = counters.iter().map(|c| ids.dense(c.clone())).collect();
        assert_eq!(dense[0].ids(), &[1, 3]);
        assert_eq!(dense[1].ids(), &[0, 1, 2]);
        assert_eq!(dense[0].counts(), &[1, 2]);
        assert_eq!(dense[0].padded_ids().len(), 8);
        assert_eq!(&dense[0].padded_ids()[2..], &[PAD_ID; 6]);
        assert_eq!(&dense[0].padded_counts()[2..], &[0; 6]);
    }

    #[test]
    fn dense_ids_serial_matches_parallel() {
        let paper = CounterData::new(vec![(7, 2.0)], 2.0);
        let counters = [
            paper.clone(),
            paper,
            CounterData::new(vec![(2, 1.0), (7, 3.0), (u64::MAX, 2.0)], 6.0),
        ];
        for papers in [
            &counters[..0],
            &counters[..1],
            &counters[..2],
            &counters[..],
        ] {
            let serial = DenseIds::build_serial(papers.iter()).unwrap();
            let parallel = DenseIds::build(papers.par_iter()).unwrap();
            assert_eq!(serial.hashes, parallel.hashes);
            for counter in papers {
                let left = serial.dense(counter.clone());
                let right = parallel.dense(counter.clone());
                assert_eq!(left.ids(), right.ids());
                assert_eq!(left.counts(), right.counts());
                assert_eq!(left.padded_ids(), right.padded_ids());
                assert_eq!(left.padded_counts(), right.padded_counts());
            }
        }
    }

    /// Times title and venue jaccards over neighboring papers of an export
    /// (`S2AND_BENCH_PAPERS`: JSON lines with `t`, `v` and `j`;
    /// `S2AND_BENCH_STOPWORDS`), hash counters against dense ones, and checks
    /// every value bit for bit.
    #[test]
    #[ignore = "benchmark"]
    fn bench_dense_jaccard_on_exported_papers() {
        use crate::{preprocess_stage_papers, HashSet, StagePaperInput};
        let papers_path = std::env::var("S2AND_BENCH_PAPERS").unwrap();
        let stopwords: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(std::env::var("S2AND_BENCH_STOPWORDS").unwrap()).unwrap(),
        )
        .unwrap();
        let words = |key: &str| -> HashSet<String> {
            stopwords[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|word| word.as_str().unwrap().to_string())
                .collect()
        };
        let (stop, venue_stop) = (words("stop"), words("venue"));
        let rows: Vec<serde_json::Value> = std::fs::read_to_string(papers_path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let ids: Vec<_> = (0..rows.len()).map(|index| index.to_string()).collect();
        let inputs: Vec<_> = rows
            .iter()
            .zip(&ids)
            .map(|(row, id)| {
                let text = |key: &str| row[key].as_str().unwrap_or("");
                StagePaperInput {
                    paper_id: id,
                    raw_title: text("t"),
                    raw_venue: text("v"),
                    raw_journal: text("j"),
                    raw_authors: &[],
                    year: None,
                    has_abstract: false,
                    predicted_language: None,
                    language_reliability: 0.0,
                }
            })
            .collect();
        let papers = preprocess_stage_papers(&inputs, true, &stop, &venue_stop);
        type Field = fn(&crate::StagePaperPreprocessed) -> &Option<CounterData>;
        let fields: [(&str, Field); 4] = [
            ("title_chars", |paper| &paper.title_chars),
            ("title_words", |paper| &paper.title_words),
            ("venue", |paper| &paper.venue_ngrams),
            ("journal", |paper| &paper.journal_ngrams),
        ];
        for (name, field) in fields {
            let start = std::time::Instant::now();
            let ids =
                DenseIds::build(papers.par_iter().filter_map(|(_, p)| field(p).as_ref())).unwrap();
            let build_ids = start.elapsed().as_secs_f64();
            let start = std::time::Instant::now();
            let dense: Vec<_> = papers
                .par_iter()
                .map(|(_, paper)| field(paper).clone().map(|counter| ids.dense(counter)))
                .collect();
            let convert = start.elapsed().as_secs_f64();
            let hashes: Vec<&Option<CounterData>> = papers.iter().map(|(_, p)| field(p)).collect();
            let entries: usize = hashes.iter().copied().flatten().map(|c| c.len()).sum();
            // Rows of a block fill: one paper against the next 256.
            let pairs: Vec<(usize, usize)> = (0..papers.len())
                .step_by(61)
                .flat_map(|i| (i + 1..(i + 257).min(papers.len())).map(move |j| (i, j)))
                .collect();
            for (left, right) in &pairs {
                let expected = counter_jaccard_data(hashes[*left], hashes[*right], f64::INFINITY);
                let actual = dense_counter_jaccard(&dense[*left], &dense[*right]);
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{name} {left} {right}"
                );
            }
            let time = |dense_path: bool| -> f64 {
                let mut best = f64::INFINITY;
                for _ in 0..5 {
                    let start = std::time::Instant::now();
                    let mut total = 0.0f64;
                    for (left, right) in &pairs {
                        total += if dense_path {
                            dense_counter_jaccard(&dense[*left], &dense[*right])
                        } else {
                            counter_jaccard_data(hashes[*left], hashes[*right], f64::INFINITY)
                        };
                    }
                    std::hint::black_box(total);
                    best = best.min(start.elapsed().as_secs_f64());
                }
                best * 1e9 / pairs.len() as f64
            };
            let (hash_ns, dense_ns) = (time(false), time(true));
            println!(
                "{name}: papers={} entries={entries} distinct={} ids={build_ids:.3}s convert={convert:.3}s pairs={} hash={hash_ns:.1}ns dense={dense_ns:.1}ns speedup={:.2}x",
                papers.len(),
                ids.hashes.len(),
                pairs.len(),
                hash_ns / dense_ns
            );
        }
    }
}
