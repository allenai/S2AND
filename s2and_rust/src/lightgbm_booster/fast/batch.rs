//! Score a tile of rows with AVX2 bit masks. Each bit represents one row.
//!
//! At each split, intersect the parent's row mask with the split decision and its complement.
//! For each leaf-index bit, OR the masks of the subtrees that first fix that bit to one.
//! Transpose those eight bit planes back to byte indices and add the original leaves in tree order.

use super::super::LgbTree;
use super::{normalize_dense_zero, FeatureValue, KeyTable, LgbModel};
use std::arch::x86_64::*;
use std::cell::RefCell;

const ROWS: usize = 256;
pub(super) const MIN_ROWS: usize = 128;
const LANES: usize = 32;
const VECTORS: usize = ROWS / LANES;
const PREFIXES: usize = 1 << 14;
// The published linker needs 10,342 masks. Limit their per-worker storage to 512 KiB.
const MAX_PREDICATES: usize = 512 * 1024 / LANES;

#[derive(Default)]
struct BatchScratch {
    decisions: Vec<__m256i>,
    reached: Vec<__m256i>,
}

impl BatchScratch {
    #[target_feature(enable = "avx2")]
    unsafe fn prepare(
        &mut self,
        predicates: usize,
        reached_len: usize,
    ) -> (&mut [__m256i], &mut [__m256i]) {
        if self.decisions.len() < predicates {
            self.decisions.resize(predicates, _mm256_setzero_si256());
        }
        if self.reached.len() < reached_len {
            self.reached.resize(reached_len, _mm256_setzero_si256());
        }
        (
            &mut self.decisions[..predicates],
            &mut self.reached[..reached_len],
        )
    }
}

thread_local! {
    static BATCH_SCRATCH: RefCell<BatchScratch> = RefCell::new(BatchScratch::default());
}

#[derive(Debug, Clone)]
pub(super) struct BatchPlan {
    features: Vec<FeatureBins>,
    trees: Vec<BatchTree>,
    predicates: usize,
    max_leaves: usize,
}

#[derive(Debug, Clone)]
struct BatchTree {
    steps: Vec<Step>,
    sources: [Vec<u16>; 8],
}

#[derive(Debug, Clone, Copy)]
struct Step {
    left: u16,
    right: u16,
    predicate: u16,
}

#[derive(Debug, Clone)]
struct FeatureBins {
    feature: usize,
    starts: Vec<u8>,
    first_predicate: usize,
    zero: u8,
    one: u8,
}

/// Rounding to f32 and then taking an ordered prefix is monotone, including at signed zero.
#[inline]
fn prefix(value: f64) -> usize {
    let rounded = value as f32;
    let bits = if rounded == 0.0 { 0 } else { rounded.to_bits() };
    let sign = ((bits as i32 >> 31) as u32) | (1 << 31);
    ((bits ^ sign) >> 18) as usize
}

impl FeatureBins {
    fn new(feature: usize, cuts: &[f64], first_predicate: usize) -> Self {
        // A short threshold list fits in fewer comparisons than a second lookup.
        let starts = if cuts.len() < 8 {
            Vec::new()
        } else {
            let mut pos = 0;
            (0..=PREFIXES)
                .map(|bucket| {
                    while pos < cuts.len() && prefix(cuts[pos]) < bucket {
                        pos += 1;
                    }
                    pos as u8
                })
                .collect()
        };
        Self {
            feature,
            starts,
            first_predicate,
            zero: cuts.partition_point(|t| *t < 0.0) as u8,
            one: cuts.partition_point(|t| *t < 1.0) as u8,
        }
    }

    #[inline]
    fn bin(&self, cuts: &[f64], value: f64) -> u8 {
        let value = normalize_dense_zero(value);
        if value == 0.0 {
            return self.zero;
        }
        if value == 1.0 {
            return self.one;
        }
        if self.starts.is_empty() {
            return cuts.partition_point(|t| *t < value) as u8;
        }
        // Only thresholds with this prefix can straddle the original f64 value.
        let bucket = prefix(value);
        let mut lo = self.starts[bucket];
        let hi = self.starts[bucket + 1];
        while lo < hi && cuts[usize::from(lo)] < value {
            lo += 1;
        }
        lo
    }
}

impl BatchTree {
    fn build(
        tree: &LgbTree,
        keys: &KeyTable,
        offsets: &[usize],
        max_leaves: usize,
    ) -> Option<Self> {
        let child_slot = |child: i32| {
            if child < 0 {
                max_leaves as u16 + (!child) as u16
            } else {
                child as u16
            }
        };
        let mut steps = Vec::with_capacity(tree.num_leaves - 1);
        for node in 0..tree.left_child.len() {
            let (slot, hi) = keys.encode_split(tree, node)?;
            steps.push(Step {
                left: child_slot(tree.left_child[node]),
                right: child_slot(tree.right_child[node]),
                predicate: (offsets[slot] + usize::from(hi)) as u16,
            });
        }
        // A subtree fixes every leaf-index bit shared by both children.
        let mut shared = vec![0u8; 2 * max_leaves];
        for (leaf, bits) in shared[max_leaves..].iter_mut().enumerate() {
            *bits = leaf as u8;
        }
        let mut sources: [Vec<u16>; 8] = Default::default();
        for (i, step) in steps.iter().enumerate().rev() {
            shared[i] = shared[usize::from(step.left)] & shared[usize::from(step.right)];
            for child in [step.left, step.right] {
                let fixed = shared[usize::from(child)] & !shared[i];
                for (bit, nodes) in sources.iter_mut().enumerate() {
                    if fixed & (1 << bit) != 0 {
                        nodes.push(child);
                    }
                }
            }
        }
        Some(Self { steps, sources })
    }

    #[target_feature(enable = "avx2")]
    unsafe fn leaf_indices(&self, decisions: &[__m256i], reached: &mut [__m256i]) -> [__m256i; 8] {
        reached[0] = _mm256_set1_epi32(-1);
        for (i, step) in self.steps.iter().enumerate() {
            let parent = reached[i];
            let right = decisions[usize::from(step.predicate)];
            reached[usize::from(step.left)] = _mm256_andnot_si256(right, parent);
            reached[usize::from(step.right)] = _mm256_and_si256(right, parent);
        }
        let mut planes = [_mm256_setzero_si256(); 8];
        for (plane, sources) in planes.iter_mut().zip(&self.sources) {
            for &source in sources {
                *plane = _mm256_or_si256(*plane, reached[usize::from(source)]);
            }
        }
        transpose(&mut planes);
        planes
    }
}

impl BatchPlan {
    pub(super) fn build(model: &LgbModel, keys: &KeyTable, max_leaves: usize) -> Option<Self> {
        // Key construction dominates small forests and trees with only a few splits.
        if !std::arch::is_x86_feature_detected!("avx2") || max_leaves < 8 || model.trees.len() < 16
        {
            return None;
        }
        let predicates: usize = keys.thresholds.iter().map(|cuts| cuts.len() * 2).sum();
        if predicates > MAX_PREDICATES {
            return None;
        }
        let mut offsets = vec![0; 2 * keys.num_features];
        let mut first = 0;
        let mut features = Vec::new();
        for &feature in &keys.used_features {
            let cuts = &keys.thresholds[feature];
            offsets[feature] = first;
            offsets[feature + keys.num_features] = first + cuts.len();
            features.push(FeatureBins::new(feature, cuts, first));
            first += 2 * cuts.len();
        }
        let trees = model
            .trees
            .iter()
            .map(|tree| BatchTree::build(tree, keys, &offsets, max_leaves))
            .collect::<Option<_>>()?;
        Some(Self {
            features,
            trees,
            predicates,
            max_leaves,
        })
    }

    pub(super) fn score<F: FeatureValue>(
        &self,
        model: &LgbModel,
        keys: &KeyTable,
        rows: &[F],
        margins: &mut [f64],
    ) -> usize {
        let done = margins.len() / MIN_ROWS * MIN_ROWS;
        if done > 0 {
            let full_rows = &rows[..done * keys.num_features];
            let full_margins = &mut margins[..done];
            BATCH_SCRATCH.with(|cell| {
                if let Ok(mut scratch) = cell.try_borrow_mut() {
                    // SAFETY: construction checked AVX2. Each tile holds 128 or 256 rectangular rows.
                    unsafe {
                        self.score_full_tiles(model, keys, full_rows, full_margins, &mut scratch)
                    };
                } else {
                    let mut scratch = BatchScratch::default();
                    // SAFETY: construction checked AVX2. Each tile holds 128 or 256 rectangular rows.
                    unsafe {
                        self.score_full_tiles(model, keys, full_rows, full_margins, &mut scratch)
                    };
                }
            });
        }
        done
    }

    #[target_feature(enable = "avx2")]
    unsafe fn score_full_tiles<F: FeatureValue>(
        &self,
        model: &LgbModel,
        keys: &KeyTable,
        rows: &[F],
        margins: &mut [f64],
        scratch: &mut BatchScratch,
    ) {
        let width = keys.num_features;
        let (decisions, reached) = scratch.prepare(self.predicates, 2 * self.max_leaves);
        for (tile, scores) in rows.chunks(ROWS * width).zip(margins.chunks_mut(ROWS)) {
            self.split_decisions(keys, tile, decisions);
            // Transposition groups rows by their position within each byte.
            let mut sums = [0.0; ROWS];
            for (tree, compiled) in model.trees.iter().zip(&self.trees) {
                let planes = compiled.leaf_indices(decisions, reached);
                for (residue, ids) in planes.iter().enumerate() {
                    let data = (ids as *const __m256i).cast::<u8>();
                    let sums = &mut sums[residue * LANES..][..scores.len() / 8];
                    for (group, part) in sums.chunks_exact_mut(4).enumerate() {
                        // The eight planes encode leaf indices from this validated tree.
                        let four = data.add(group * 4).cast::<i32>().read_unaligned();
                        let indices = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(four));
                        let values = _mm256_i32gather_pd::<8>(tree.leaf_value.as_ptr(), indices);
                        let total = _mm256_add_pd(_mm256_loadu_pd(part.as_ptr()), values);
                        _mm256_storeu_pd(part.as_mut_ptr(), total);
                    }
                }
            }
            for (i, score) in scores.iter_mut().enumerate() {
                *score = sums[(i % 8) * LANES + i / 8];
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn split_decisions<F: FeatureValue>(
        &self,
        keys: &KeyTable,
        tile: &[F],
        decisions: &mut [__m256i],
    ) {
        let width = keys.num_features;
        for lookup in &self.features {
            let cuts = &keys.thresholds[lookup.feature];
            let mut bins = [i8::MIN; ROWS];
            let mut missing = [0u32; VECTORS];
            for (i, row) in tile.chunks_exact(width).enumerate() {
                let v = row[lookup.feature].widen();
                if v.is_nan() {
                    missing[i / LANES] |= 1 << (i % LANES);
                } else {
                    bins[i] = (lookup.bin(cuts, v) ^ 128) as i8;
                }
            }
            let missing = _mm256_loadu_si256(missing.as_ptr().cast());
            let keys: [__m256i; VECTORS] =
                std::array::from_fn(|g| _mm256_loadu_si256(bins.as_ptr().add(g * LANES).cast()));
            for hi in 0..cuts.len() {
                let bound = _mm256_set1_epi8((hi as u8 ^ 128) as i8);
                let bits: [i32; VECTORS] = std::array::from_fn(|g| {
                    _mm256_movemask_epi8(_mm256_cmpgt_epi8(keys[g], bound))
                });
                let right = _mm256_loadu_si256(bits.as_ptr().cast());
                decisions[lookup.first_predicate + hi] = right;
                decisions[lookup.first_predicate + cuts.len() + hi] =
                    _mm256_or_si256(right, missing);
            }
        }
    }
}

/// Transpose each independent eight-by-eight bit matrix within the vectors.
#[target_feature(enable = "avx2")]
unsafe fn transpose(planes: &mut [__m256i; 8]) {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn swap<const SHIFT: i32>(planes: &mut [__m256i; 8], mask: i8) {
        let mask = _mm256_set1_epi8(mask);
        for i in 0..8 {
            if i & SHIFT as usize == 0 {
                let j = i + SHIFT as usize;
                let delta = _mm256_and_si256(
                    _mm256_xor_si256(_mm256_srli_epi16::<SHIFT>(planes[i]), planes[j]),
                    mask,
                );
                planes[j] = _mm256_xor_si256(planes[j], delta);
                planes[i] = _mm256_xor_si256(planes[i], _mm256_slli_epi16::<SHIFT>(delta));
            }
        }
    }
    swap::<1>(planes, 0x55);
    swap::<2>(planes, 0x33);
    swap::<4>(planes, 0x0f);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coarse_bins_resolve_colliding_thresholds_at_double_precision() {
        let cuts = [
            f64::NEG_INFINITY,
            -f64::MAX,
            -1.0,
            -0.0,
            1.0f64.next_down(),
            1.0,
            1.0f64.next_up(),
            2.0,
            f64::MAX,
            f64::INFINITY,
        ];
        let lookup = FeatureBins::new(0, &cuts, 0);
        for cut in cuts {
            for value in [cut.next_down(), cut, cut.next_up()] {
                let expected = cuts.partition_point(|t| *t < normalize_dense_zero(value));
                assert_eq!(usize::from(lookup.bin(&cuts, value)), expected);
            }
        }
    }
}
