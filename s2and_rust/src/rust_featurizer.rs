use super::*;
use crate::feature_schema as columns;
use crate::lightgbm_booster::{RowSpecialization, RustLightGBMBooster};

#[pyclass]
#[derive(Clone)]
pub(crate) struct RustFeaturizer {
    signatures: Arc<HashMap<String, SignatureData>>,
    signature_ids: Arc<Vec<String>>,
    papers: Arc<HashMap<PaperId, PaperData>>,
    /// Gram counts of each coauthor name, subtracted from a paper's to exclude a signature's own author.
    name_grams: Arc<NameGrams>,
    name_tuples: Arc<HashMap<String, HashSet<String>>>,
    cluster_seeds_disallow: HashSet<(String, String)>,
    cluster_seeds_require: HashMap<String, ClusterId>,
    cluster_seed_require_value: f64,
    cluster_seed_disallow_value: f64,
    legacy_paper_years: bool,
    name_counts_manifest_sha256: Option<String>,
    cluster_seeds_disallow_index: OnceLock<HashMap<String, HashSet<String>>>,
}

#[cfg(test)]
mod constraint_key_tests {
    use super::*;

    /// A deterministic xorshift generator, so the test needs no new dependency.
    struct XorShift(u64);

    impl XorShift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, bound: usize) -> usize {
            (self.next() % bound as u64) as usize
        }

        fn tokens(&mut self, vocabulary: &[&str], max_count: usize) -> String {
            let count = self.below(max_count + 1);
            let tokens: Vec<&str> = (0..count)
                .map(|_| vocabulary[self.below(vocabulary.len())])
                .collect();
            // Odd spacing checks that splitting matches split_whitespace.
            let separator = if self.below(8) == 0 { "  " } else { " " };
            tokens.join(separator)
        }
    }

    const FIRST_TOKENS: [&str; 14] = [
        "j", "jo", "john", "johnny", "james", "jim", "xiao", "qing", "xiaoqing", "jean", "daniel",
        "é", "émile", "x",
    ];
    const MIDDLE_TOKENS: [&str; 18] = [
        "a",
        "b",
        "j",
        "anne",
        "ann",
        "marie",
        "maria",
        "van",
        "de",
        "der",
        "mac",
        "al",
        "é",
        "ö",
        "q",
        "daniel",
        "dan",
        "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz",
    ];
    const LASTS: [&str; 7] = [
        "smith", "ou yang", "ouyang", "li", "lee", "van dyke", "vandyke",
    ];

    fn signature(first: String, middle: String, last: &str, orcid: Option<&str>) -> SignatureData {
        SignatureData {
            first: Some(first.clone()),
            middle: Some(middle),
            last_normalized: Some(last.to_string()),
            orcid: orcid.map(str::to_string),
            email: None,
            affiliations: None,
            coauthors: SignatureCoauthors::default(),
            position: 0,
            paper_id: "p".to_string(),
            name_counts: None,
            middle_initial_counts: Vec::new(),
            adv_name: Some(first),
            cjk_given_name: None,
        }
    }

    fn featurizer(rng: &mut XorShift, count: usize) -> RustFeaturizer {
        let mut signatures = HashMap::default();
        let mut signature_ids = Vec::new();
        for index in 0..count {
            let first = rng.tokens(&FIRST_TOKENS, 3);
            let middle = if rng.below(10) == 0 {
                // Past the stack capacities, so the hash-set fallback runs too.
                vec!["anne"; 20].join(" ")
            } else {
                rng.tokens(&MIDDLE_TOKENS, 4)
            };
            let last = LASTS[rng.below(LASTS.len())];
            let orcid = [None, None, Some("0000-0001"), Some("0000-0002")][rng.below(4)];
            let signature_id = format!("s{index}");
            let mut data = signature(first, middle, last, orcid);
            // Some names stand for CJK-script given names (tag H), joined initials (tag J) or
            // spelled middle initials (tag S), so the keyed CJK and joined-initials rules run too.
            let tokens: Vec<String> = data
                .first_normalized()
                .unwrap_or("")
                .split_whitespace()
                .chain(data.middle.as_deref().unwrap_or("").split_whitespace())
                .map(str::to_string)
                .collect();
            match rng.below(4) {
                0 => data.cjk_given_name = Some(format!("H{}", tokens.concat())),
                1 if !tokens.is_empty() => {
                    let initials: String = tokens.iter().filter_map(|t| t.chars().next()).collect();
                    data.cjk_given_name = Some(format!("J{initials}"));
                }
                // Spelled middle initials (tag S) name the last middle token.
                2 if tokens.len() > 1 => {
                    data.cjk_given_name = Some(format!("S{}", tokens[tokens.len() - 1]));
                }
                _ => {}
            }
            signatures.insert(signature_id.clone(), data);
            signature_ids.push(signature_id);
        }
        let mut name_tuples = HashMap::default();
        for (a, b) in [
            ("john", "johnny"),
            ("james", "jim"),
            ("xiao", "xiaoqing"),
            ("jean", "j"),
        ] {
            crate::insert_name_tuple_alias(&mut name_tuples, a.to_string(), b.to_string());
        }
        let mut cluster_seeds_require = HashMap::default();
        for _ in 0..count / 5 {
            let signature_id = format!("s{}", rng.below(count));
            let cluster = match rng.below(4) {
                0 => ClusterId::Str("profile".to_string()),
                value => ClusterId::Int(value as i64),
            };
            cluster_seeds_require.insert(signature_id, cluster);
        }
        let mut cluster_seeds_disallow = HashSet::default();
        for _ in 0..count / 5 {
            let left = format!("s{}", rng.below(count));
            let right = format!("s{}", rng.below(count));
            cluster_seeds_disallow.insert(canonical_signature_pair_owned(left, right));
        }
        RustFeaturizer {
            signatures: Arc::new(signatures),
            signature_ids: Arc::new(signature_ids),
            papers: Arc::new(HashMap::default()),
            name_grams: Arc::new(NameGrams::default()),
            name_tuples: Arc::new(name_tuples),
            cluster_seeds_disallow,
            cluster_seeds_require,
            cluster_seed_require_value: -1.0,
            cluster_seed_disallow_value: 1e6,
            legacy_paper_years: false,
            name_counts_manifest_sha256: None,
            cluster_seeds_disallow_index: OnceLock::new(),
        }
    }

    #[test]
    fn keyed_constraints_match_the_per_pair_reference() {
        let mut rng = XorShift(0x5eed_1234_abcd_0001);
        for _ in 0..3 {
            let featurizer = featurizer(&mut rng, 160);
            let entries: Vec<(&str, &SignatureData)> = featurizer
                .signature_ids
                .iter()
                .map(|signature_id| (signature_id.as_str(), &featurizer.signatures[signature_id]))
                .collect();
            let keys = featurizer.constraint_keys(&entries);
            let mut outcomes = HashSet::default();
            for flags in 0..8_u8 {
                let (dont_merge, dont_use_seeds, suppress_orcid) =
                    (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
                for left in 0..entries.len() {
                    for right in 0..entries.len() {
                        if left == right {
                            continue;
                        }
                        let (left_id, s1) = entries[left];
                        let (right_id, s2) = entries[right];
                        let expected = featurizer.constraint_value_from_records(
                            left_id,
                            right_id,
                            s1,
                            s2,
                            0.0,
                            1e4,
                            dont_merge,
                            dont_use_seeds,
                            suppress_orcid,
                        );
                        let actual = featurizer.constraint_value_from_keys(
                            &keys,
                            left,
                            right,
                            0.0,
                            1e4,
                            dont_merge,
                            dont_use_seeds,
                            suppress_orcid,
                        );
                        assert_eq!(
                            expected.map(f64::to_bits),
                            actual.map(f64::to_bits),
                            "{left_id} {right_id} flags={flags}"
                        );
                        outcomes.insert(expected.map(f64::to_bits));
                    }
                }
            }
            // Every outcome occurs, so no branch went untested.
            for value in [None, Some(0.0), Some(1e4), Some(-1.0), Some(1e6)] {
                assert!(
                    outcomes.contains(&value.map(f64::to_bits)),
                    "{value:?} never occurred"
                );
            }
        }
    }

    #[test]
    fn name_memos_match_the_per_pair_results() {
        let mut rng = XorShift(0x5eed_0000_0000_0042);
        let featurizer = featurizer(&mut rng, 120);
        let entries: Vec<(&str, &SignatureData)> = featurizer
            .signature_ids
            .iter()
            .map(|signature_id| (signature_id.as_str(), &featurizer.signatures[signature_id]))
            .collect();
        let keys = featurizer.constraint_keys(&entries);
        let signatures: Vec<&SignatureData> = entries.iter().map(|entry| entry.1).collect();
        let count = signatures.len();
        let mut conflicts = TileConflictMemo::default();
        let mut tile_names = TileNameMemo::default();
        // Kept across tiles, so it fills past NAME_MEMO_MAX_PAIRS and starts over.
        let mut pair_names = PairNameMemo::default();
        let mut conflict_outcomes = HashSet::default();
        // The fill's tile shape, and one that cuts names across tile edges.
        for (row_band, column_block) in [(64, 128), (7, 13)] {
            for band_start in (0..count).step_by(row_band) {
                let band_end = (band_start + row_band).min(count);
                for column_start in (0..count).step_by(column_block) {
                    let column_end = (column_start + column_block).min(count);
                    conflicts.begin_tile(
                        &keys.name_ids,
                        band_start..band_end,
                        column_start..column_end,
                    );
                    tile_names.begin_tile(
                        signatures[band_start..band_end].iter().copied(),
                        signatures[column_start..column_end].iter().copied(),
                    );
                    for left in band_start..band_end {
                        for right in column_start..column_end {
                            let (row, column) = (left - band_start, right - column_start);
                            let conflict = RustFeaturizer::keyed_names_conflict(&keys, left, right);
                            conflict_outcomes.insert(conflict);
                            let names = name_only_features(signatures[left], signatures[right])
                                .map(f64::to_bits);
                            // The second read of a pair comes from the memo.
                            for _ in 0..2 {
                                let memo_conflict = conflicts.conflict(row, column, || {
                                    RustFeaturizer::keyed_names_conflict(&keys, left, right)
                                });
                                assert_eq!(memo_conflict, conflict, "{left} {right}");
                                let tile = tile_names
                                    .features(row, column, signatures[left], signatures[right])
                                    .map(f64::to_bits);
                                assert_eq!(tile, names, "{left} {right}");
                                let pair = pair_names
                                    .features(signatures[left], signatures[right])
                                    .map(f64::to_bits);
                                assert_eq!(pair, names, "{left} {right}");
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(conflict_outcomes.len(), 2, "both conflict outcomes occur");
    }

    #[test]
    fn views_keep_a_subset_of_the_shared_signature_map() {
        let mut rng = XorShift(0x5eed_0000_0000_0007);
        let full = featurizer(&mut rng, 2);
        pyo3::prepare_freethreaded_python();
        let view = Python::with_gil(|py| {
            full.view_with_cluster_seed_sidecars(py, vec!["s1".to_string()], None, None, Some(1))
        })
        .expect("view over one signature");
        assert_eq!(view.signature_id_order(), ["s1".to_string()]);
        assert_eq!(view.signatures.len(), 2);
    }
}

#[cfg(test)]
mod compact_index_tests {
    use super::{select_signature_index_layout, SignatureIndexLayout};

    #[test]
    fn dense_indices_keep_global_index_arrays() {
        let selection = select_signature_index_layout(4, 3, || [0, 1, 2, 1, 2, 3].into_iter(), 8)
            .expect("valid dense indices should select a layout");
        assert!(matches!(selection, SignatureIndexLayout::Dense { .. }));
    }

    #[test]
    fn sparse_indices_select_compact_storage() {
        let selection = select_signature_index_layout(
            10_000_001,
            2,
            || [0, 10_000_000, 10_000_000, 0].into_iter(),
            8,
        )
        .expect("valid sparse indices should select a layout");
        let owned_selection = select_signature_index_layout(
            10_000_001,
            2,
            || [0, 10_000_000, 10_000_000, 0].into_iter(),
            0,
        )
        .expect("valid owned sparse indices should select a layout");
        let SignatureIndexLayout::Compact { global_indices } = selection else {
            panic!("sparse indices must select compact storage");
        };
        assert!(matches!(
            owned_selection,
            SignatureIndexLayout::Compact { .. }
        ));
        assert_eq!(global_indices, vec![0, 10_000_000]);
        assert!(global_indices.capacity() <= 4);
    }

    #[test]
    fn repeated_pairs_keep_bounded_direct_dense_layout() {
        let repeated_indices = (0..200).map(|offset| if offset % 2 == 0 { 0 } else { 9 });
        let borrowed = select_signature_index_layout(10, 100, || repeated_indices.clone(), 8)
            .expect("valid borrowed indices should select a layout");
        let owned = select_signature_index_layout(10, 100, || repeated_indices.clone(), 0)
            .expect("valid owned indices should select a layout");
        assert!(matches!(borrowed, SignatureIndexLayout::Dense { .. }));
        assert!(matches!(owned, SignatureIndexLayout::Dense { .. }));
    }

    #[test]
    fn layout_selection_rejects_out_of_range_indices() {
        let error = select_signature_index_layout(2, 1, || [0, 2].into_iter(), 8)
            .expect_err("out-of-range indices must fail");
        assert!(error.contains("index=2 signature_count=2"));
    }
}

/// Per-signature constraint inputs, split once for all pairs of one call.
struct ConstraintKeys<'a> {
    signature_ids: Vec<&'a str>,
    names: Vec<ConstraintNameKey<'a>>,
    /// Interned (first, middle, last, CJK given name) per entry: entries with
    /// equal ids have equal `names` and `first_ids`, so equal name conflicts.
    name_ids: Vec<u32>,
    orcids: Vec<Option<&'a str>>,
    requires: Vec<Option<&'a ClusterId>>,
    /// Whether a signature appears in any disallowed seed pair.
    in_disallow: Vec<bool>,
    first_ids: Vec<u32>,
    /// Sorted ids of the first names each interned first name aliases.
    first_aliases: Vec<Vec<u32>>,
    /// Name conflicts that block distances score instead of forbidding.
    orcid_name_waivers: Option<OrcidNameWaivers>,
}

/// Name conflicts waived because an ORCID's own mentions disprove them.
///
/// Equal ORCIDs override the name rules, so one ORCID can hold mentions whose
/// names conflict, say "André J." and "André A.". Such a mention then forbids
/// the person's papers without an ORCID, which carry the other name form.
struct OrcidNameWaivers {
    /// Per entry: the slot in `fitting` of its ORCID and name when its name
    /// conflicts with another mention of the same ORCID, else `u32::MAX`.
    contradicted: Vec<u32>,
    /// Per entry: its name's id when it has no ORCID, else `u32::MAX`.
    outside_names: Vec<u32>,
    /// Per slot: the sorted ids of the outside names whose conflict is waived.
    fitting: Vec<Vec<u32>>,
}

impl OrcidNameWaivers {
    fn waives(&self, left: usize, right: usize) -> bool {
        let (slot, other) = match (self.contradicted[left], self.contradicted[right]) {
            (u32::MAX, u32::MAX) => return false,
            (slot, u32::MAX) => (slot, right),
            (u32::MAX, slot) => (slot, left),
            // Two ORCIDs: neither side is a mention without one.
            _ => return false,
        };
        // `u32::MAX`, for a mention with an ORCID, is in no list.
        self.fitting[slot as usize]
            .binary_search(&self.outside_names[other])
            .is_ok()
    }
}

/// Reject an ORCID name waiver setting that would waive on no evidence.
fn checked_orcid_name_waiver(setting: Option<(usize, f64)>) -> PyResult<Option<(usize, f64)>> {
    if let Some((min_full_names, max_conflict_share)) = setting {
        // The range test also rejects NaN.
        if min_full_names == 0 || !(0.0..=1.0).contains(&max_conflict_share) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "orcid_name_waiver must be None or (mentions >= 1, share in [0, 1]), got ({min_full_names}, {max_conflict_share})"
            )));
        }
    }
    Ok(setting)
}

/// Fewest mentions of an ORCID that must show the second name form. One
/// mention with a wrong ORCID then cannot waive a conflict by itself.
const ORCID_WAIVER_MIN_SECOND_FORM_MENTIONS: usize = 2;

/// Whether a normalized first name holds a word longer than one character.
/// "j p", from "J.-P.", is two initials and not a full first name.
fn has_full_first_name(signature: &SignatureData) -> bool {
    signature.first_normalized().is_some_and(|first| {
        first
            .split_whitespace()
            .any(|word| word.chars().nth(1).is_some())
    })
}

/// The signature strings `constraint_names_conflict` reads, through
/// `ConstraintNameKey` and the interned first name.
type NameConflictInputs<'a> = (&'a str, &'a str, &'a str, Option<&'a str>);

/// Name-conflict results memoized over one fill tile.
///
/// Rows and columns get tile-local indices of their `ConstraintKeys` name
/// ids, and each index pair is checked once. A tile has at most a few
/// hundred names, so the table stays below 64 KiB and is reset per tile.
#[derive(Default)]
struct TileConflictMemo {
    local: HashMap<u32, u32>,
    row_ids: Vec<u32>,
    column_ids: Vec<u32>,
    /// Per (row index, column index): 0 unchecked, 1 no conflict, 2 conflict.
    /// Empty when the tile has too many names to tabulate.
    cells: Vec<u8>,
    width: usize,
}

impl TileConflictMemo {
    fn begin_tile(
        &mut self,
        name_ids: &[u32],
        rows: std::ops::Range<usize>,
        columns: std::ops::Range<usize>,
    ) {
        self.local.clear();
        self.row_ids.clear();
        self.column_ids.clear();
        for &id in &name_ids[rows] {
            let next = self.local.len() as u32;
            self.row_ids.push(*self.local.entry(id).or_insert(next));
        }
        for &id in &name_ids[columns] {
            let next = self.local.len() as u32;
            self.column_ids.push(*self.local.entry(id).or_insert(next));
        }
        self.width = self.local.len();
        self.cells.clear();
        if self.width * self.width <= TILE_NAME_MEMO_MAX_CELLS {
            self.cells.resize(self.width * self.width, 0);
        }
    }

    /// `check()` for tile row `row` and column `column`, computed once per
    /// pair of names.
    #[inline]
    fn conflict(&mut self, row: usize, column: usize, check: impl FnOnce() -> bool) -> bool {
        if self.cells.is_empty() {
            return check();
        }
        let cell = &mut self.cells
            [self.row_ids[row] as usize * self.width + self.column_ids[column] as usize];
        if *cell == 0 {
            *cell = 1 + u8::from(check());
        }
        *cell == 2
    }
}

/// Pair feature columns that read only the two signatures' first, middle and
/// feature-name strings, in `name_only_features` order.
const NAME_ONLY_COLUMNS: [usize; 9] = [
    columns::FIRST_NAMES_EQUAL,
    columns::MIDDLE_NAMES_EQUAL,
    columns::MIDDLE_ONE_MISSING,
    columns::SINGLE_CHAR_FIRST,
    columns::SINGLE_CHAR_MIDDLE,
    columns::LEVENSHTEIN,
    columns::PREFIX,
    columns::LCS,
    columns::JARO,
];

/// The `NAME_ONLY_COLUMNS` values of one pair.
#[inline]
fn name_only_features(s1: &SignatureData, s2: &SignatureData) -> [f64; NAME_ONLY_COLUMNS.len()] {
    let (first1, first2) = (s1.first_normalized(), s2.first_normalized());
    let (middle1, middle2) = (s1.middle.as_deref(), s2.middle.as_deref());
    let advanced = name_text_features(s1.adv_name_for_features(), s2.adv_name_for_features());
    [
        first_names_equal(first1, first2),
        middle_names_equal(middle1, middle2),
        middle_one_missing(middle1, middle2),
        single_char_first(first1, first2),
        single_char_middle(middle1, middle2),
        advanced[0],
        advanced[1],
        advanced[2],
        advanced[3],
    ]
}

/// The strings `name_only_features` reads from one signature.
type NameKey<'a> = (Option<&'a str>, Option<&'a str>, Option<&'a str>);

fn name_key(signature: &SignatureData) -> NameKey<'_> {
    (
        signature.first_normalized(),
        signature.middle.as_deref(),
        signature.adv_name_for_features(),
    )
}

/// Most name pairs one memo holds; a full memo starts over.
const NAME_MEMO_MAX_PAIRS: usize = 4096;
/// Most name-id cells a fill tile's dense memo table holds (256 KiB).
const TILE_NAME_MEMO_MAX_CELLS: usize = 1 << 16;

/// `name_only_features` memoized over one fill tile.
///
/// Subblocks group signatures by first name, so a tile's pairs repeat few
/// name pairs, while the string distances cost ~2,700 cycles per pair. Each
/// tile row and column gets a name id, and each id pair is computed once.
/// `begin_tile` clears the memo, so it holds at most one tile's names and
/// `NAME_MEMO_MAX_PAIRS` values: its memory does not grow with the block.
#[derive(Default)]
struct TileNameMemo<'a> {
    ids: HashMap<NameKey<'a>, u32>,
    row_ids: Vec<u32>,
    column_ids: Vec<u32>,
    /// Value slot per (row id, column id) cell; `u32::MAX` until computed.
    /// Empty when the tile has too many names to tabulate.
    slots: Vec<u32>,
    width: usize,
    values: Vec<[f64; NAME_ONLY_COLUMNS.len()]>,
}

impl<'a> TileNameMemo<'a> {
    /// Name ids for a tile's rows and columns, in order.
    fn begin_tile(
        &mut self,
        rows: impl Iterator<Item = &'a SignatureData>,
        columns: impl Iterator<Item = &'a SignatureData>,
    ) {
        self.ids.clear();
        self.values.clear();
        self.row_ids.clear();
        self.column_ids.clear();
        for signature in rows {
            let next = self.ids.len() as u32;
            self.row_ids
                .push(*self.ids.entry(name_key(signature)).or_insert(next));
        }
        for signature in columns {
            let next = self.ids.len() as u32;
            self.column_ids
                .push(*self.ids.entry(name_key(signature)).or_insert(next));
        }
        self.width = self.ids.len();
        self.slots.clear();
        if self.width * self.width <= TILE_NAME_MEMO_MAX_CELLS {
            self.slots.resize(self.width * self.width, u32::MAX);
        }
    }

    /// Equal to `name_only_features(s1, s2)` for tile row `row` and column
    /// `column`, which hold `s1` and `s2`.
    #[inline]
    fn features(
        &mut self,
        row: usize,
        column: usize,
        s1: &SignatureData,
        s2: &SignatureData,
    ) -> [f64; NAME_ONLY_COLUMNS.len()] {
        if self.slots.is_empty() {
            return name_only_features(s1, s2);
        }
        let cell = self.row_ids[row] as usize * self.width + self.column_ids[column] as usize;
        let slot = self.slots[cell];
        if slot != u32::MAX {
            return self.values[slot as usize];
        }
        let values = name_only_features(s1, s2);
        if self.values.len() < NAME_MEMO_MAX_PAIRS {
            self.slots[cell] = self.values.len() as u32;
            self.values.push(values);
        }
        values
    }
}

/// `name_only_features` memoized over arbitrary pairs, such as linker pairs.
///
/// Name ids are looked up by signature address, then by name strings. The
/// memo lives for one scoring call, whose borrowed signatures keep their
/// addresses, and starts over when it holds `NAME_MEMO_MAX_PAIRS` pairs.
#[derive(Default)]
struct PairNameMemo<'a> {
    by_signature: HashMap<usize, u32>,
    by_names: HashMap<NameKey<'a>, u32>,
    pairs: HashMap<u64, [f64; NAME_ONLY_COLUMNS.len()]>,
}

impl<'a> PairNameMemo<'a> {
    fn name_id(&mut self, signature: &'a SignatureData) -> u32 {
        let address = signature as *const SignatureData as usize;
        if let Some(id) = self.by_signature.get(&address) {
            return *id;
        }
        let next = self.by_names.len() as u32;
        let id = *self.by_names.entry(name_key(signature)).or_insert(next);
        self.by_signature.insert(address, id);
        id
    }

    /// Equal to `name_only_features(s1, s2)`.
    fn features(
        &mut self,
        s1: &'a SignatureData,
        s2: &'a SignatureData,
    ) -> [f64; NAME_ONLY_COLUMNS.len()] {
        if self.pairs.len() >= NAME_MEMO_MAX_PAIRS
            || self.by_signature.len() >= 4 * NAME_MEMO_MAX_PAIRS
        {
            self.by_signature.clear();
            self.by_names.clear();
            self.pairs.clear();
        }
        let key = (u64::from(self.name_id(s1)) << 32) | u64::from(self.name_id(s2));
        *self
            .pairs
            .entry(key)
            .or_insert_with(|| name_only_features(s1, s2))
    }
}

/// The SPECTER cosine feature of one pair, plus one; NaN unless both papers
/// are English or unknown and have nonzero vectors.
fn specter_pair_feature(p1: &PaperData, p2: &PaperData) -> f64 {
    let english_or_unknown =
        |paper: &PaperData| matches!(paper.predicted_language.as_deref(), Some("en" | "un"));
    if !(english_or_unknown(p1) && english_or_unknown(p2)) {
        return f64::NAN;
    }
    let (Some(specter_a), Some(specter_b)) = (p1.specter.as_ref(), p2.specter.as_ref()) else {
        return f64::NAN;
    };
    // Match s2and.featurizer._specter_vector_or_none: all-zero SPECTER
    // vectors are treated as missing, yielding NaN.
    // The Arrow ingest path keeps all-zero rows as real vectors, so the
    // missing-vector check has to live here instead of at the ingest
    // boundary.
    let a_zero = p1
        .specter_norm
        .map_or_else(|| specter_a.iter().all(|v| *v == 0.0), |norm| norm == 0.0);
    let b_zero = p2
        .specter_norm
        .map_or_else(|| specter_b.iter().all(|v| *v == 0.0), |norm| norm == 0.0);
    if a_zero || b_zero {
        return f64::NAN;
    }
    let score = match (p1.specter_norm, p2.specter_norm) {
        (Some(norm_a), Some(norm_b)) if specter_a.len() == specter_b.len() => {
            pair_cosine_sim_with_norms(specter_a, norm_a, specter_b, norm_b)
        }
        _ => cosine_sim_vec_f32(specter_a, specter_b),
    };
    score + 1.0
}

/// Pairs featurized and scored per pool task in fused scoring. Tiles of 64
/// to 256 pairs measured alike; 4,096 cost 15% and 16,384 cost 70% more, as
/// the scorer's tables and the tile buffers left the caches.
const FUSED_SCORING_TILE: usize = 256;
thread_local! {
    /// Each pool thread's one-pass buffers: unlabeled pairs, then main and
    /// nameless feature rows. Reused across tiles and calls, so the fill does
    /// not churn the allocator.
    static ONE_PASS_BUFFERS: std::cell::RefCell<(Vec<(u32, u32, usize)>, Vec<f64>, Vec<f64>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

/// Most unlabeled pairs the one-pass fill featurizes and scores together;
/// enough rows for pruned-tree groups, small enough to keep buffers in cache.
const ONE_PASS_SCORING_BATCH: usize = 1024;

/// Full feature columns that depend only on the two signatures' names. Pairs
/// between the same two names share them, so the main model scores such
/// pairs once their splits are fixed: QuickScorer starts them from these
/// splits' masks and skips their keys; lockstep prunes the splits.
const NAME_FEATURE_COLUMNS: [usize; 16] = [
    columns::FIRST_NAMES_EQUAL,
    columns::MIDDLE_INITIALS_OVERLAP,
    columns::MIDDLE_NAMES_EQUAL,
    columns::MIDDLE_ONE_MISSING,
    columns::SINGLE_CHAR_FIRST,
    columns::SINGLE_CHAR_MIDDLE,
    columns::FIRST_NAME_COUNT_MIN,
    columns::LAST_FIRST_NAME_COUNT_MIN,
    columns::LAST_NAME_COUNT_MIN,
    columns::LAST_FIRST_INITIAL_COUNT_MIN,
    columns::FIRST_NAME_COUNT_MAX,
    columns::LAST_FIRST_NAME_COUNT_MAX,
    columns::LEVENSHTEIN,
    columns::PREFIX,
    columns::LCS,
    columns::JARO,
];

/// Full feature columns that are often missing (NaN). Pairs missing the same
/// ones share the nameless model's trees pruned of those splits.
const OFTEN_MISSING_FEATURE_COLUMNS: [usize; 9] = [
    columns::AFFILIATION_OVERLAP,
    columns::EMAIL_PREFIX_EQUAL,
    columns::EMAIL_SUFFIX_EQUAL,
    columns::VENUE_OVERLAP,
    columns::JOURNAL_OVERLAP,
    columns::SPECTER_COSINE_SIM,
    columns::COAUTHOR_OVERLAP,
    columns::COAUTHOR_SIMILARITY,
    columns::COAUTHOR_MATCH,
];

/// Specialization roles for pair scoring: the main model fixes its name
/// features, and the nameless model the NaN-ness of often-missing features.
fn pair_scoring_specializations(
    main_indices: &[usize],
    main: &RustLightGBMBooster,
    nameless: Option<(&[usize], &RustLightGBMBooster)>,
) -> (Option<RowSpecialization>, Option<RowSpecialization>) {
    let positions = |indices: &[usize], columns: &[usize]| -> Vec<usize> {
        indices
            .iter()
            .enumerate()
            .filter(|(_, column)| columns.contains(column))
            .map(|(position, _)| position)
            .collect()
    };
    let main_spec =
        main.row_specialization(positions(main_indices, &NAME_FEATURE_COLUMNS), Vec::new());
    let nameless_spec = nameless.and_then(|(indices, booster)| {
        booster.row_specialization(
            Vec::new(),
            positions(indices, &OFTEN_MISSING_FEATURE_COLUMNS),
        )
    });
    (main_spec, nameless_spec)
}

/// Pair features that only the pairwise models read, and that cost most to
/// compute: a pair that is not scored can leave them missing.
const MODEL_ONLY_FEATURE_COLUMNS: [usize; 2] =
    [columns::COAUTHOR_SIMILARITY, columns::TITLE_OVERLAP_CHARS];

/// Papers from which a featurizer frees its rows on the pool. Smaller ones
/// free them in place: there, cross-thread frees and the forced collect that
/// follows them cost more than the frees they spread.
const PARALLEL_FREE_MIN_PAPERS: usize = 20_000;

/// Drop `rows` on the current pool when `parallel`, else on this thread.
fn drop_rows<T: Send>(rows: Vec<T>, parallel: bool) {
    if parallel {
        rows.into_par_iter().for_each(drop);
    } else {
        drop(rows);
    }
}

/// A raw output pointer shared by pool tasks that write disjoint offsets.
struct SharedOutput(*mut f64);

// SAFETY: tasks write disjoint offsets of one live buffer.
unsafe impl Send for SharedOutput {}
unsafe impl Sync for SharedOutput {}

impl SharedOutput {
    /// # Safety
    /// `offset` is in bounds, and no other task writes it concurrently.
    #[inline]
    unsafe fn write(&self, offset: usize, value: f64) {
        *self.0.add(offset) = value;
    }
}

/// A feature value as the pairwise model reads it: `nan_value` for a missing
/// value, unless `nan_value` is itself NaN.
#[inline]
fn model_input(value: f64, nan_value: f64) -> f64 {
    if value.is_nan() && !nan_value.is_nan() {
        nan_value
    } else {
        value
    }
}

/// A row-major `(rows, cols)` NumPy matrix from a flat vector.
fn rows_matrix<'py, T: numpy::Element>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    values: Vec<T>,
    name: &str,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    numpy::ndarray::Array2::from_shape_vec((rows, cols), values)
        .map(|array| array.into_pyarray(py))
        .map_err(|err| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "Failed to build {name} matrix: {err}"
            ))
        })
}

#[derive(Clone, Copy)]
struct PairAggregateRowRange {
    row_offset: usize,
    start: usize,
    stop: usize,
}

struct PairAggregateBuffers {
    counts: Vec<u32>,
    valid_counts: Vec<u64>,
    sums: Vec<f64>,
    mins: Vec<f64>,
    maxs: Vec<f64>,
}

struct LinkerPairDistanceAccumulator {
    counts: Vec<u32>,
    sums: Vec<f64>,
    mins: Vec<f64>,
    top_distances: Vec<f64>,
    hard_disallow_pair_count: u64,
}

#[derive(Debug)]
enum SignatureIndexLayout {
    Dense { max_index: usize },
    Compact { global_indices: Vec<usize> },
}

enum BorrowedSignaturePaperLookup<'data> {
    Dense(Vec<Option<(&'data SignatureData, &'data PaperData)>>),
    Compact {
        lookup: Vec<(&'data SignatureData, &'data PaperData)>,
        left_indices: Vec<u32>,
        right_indices: Vec<u32>,
    },
}

enum OwnedSignaturePaperLookup<'data> {
    Dense(Vec<Option<(&'data SignatureData, &'data PaperData)>>),
    Compact(Vec<(&'data SignatureData, &'data PaperData)>),
}

fn select_signature_index_layout<IndexIter, BuildIndexIter>(
    signature_count: usize,
    pair_count: usize,
    indices: BuildIndexIter,
    compact_remap_bytes_per_pair: usize,
) -> Result<SignatureIndexLayout, String>
where
    IndexIter: Iterator<Item = u32>,
    BuildIndexIter: Fn() -> IndexIter,
{
    let mut max_index = None::<usize>;
    for raw_index in indices() {
        let index = raw_index as usize;
        if index >= signature_count {
            return Err(format!(
                "pair index out of range: index={} signature_count={}",
                index, signature_count
            ));
        }
        max_index = Some(max_index.map_or(index, |current| current.max(index)));
    }
    let Some(max_index) = max_index else {
        return Ok(SignatureIndexLayout::Dense { max_index: 0 });
    };

    let dense_lookup_bytes = (max_index as u128 + 1)
        * std::mem::size_of::<Option<(&SignatureData, &PaperData)>>() as u128;
    // Direct dense construction uses the lookup itself as the seen-index set.
    // When that lookup is no larger than the two u32 arrays eliminated from
    // the old tuple path (and no larger than a borrowed compact remap), it is
    // both memory-safe against the old path and avoids all hashing.
    let direct_dense_budget_bytes = pair_count as u128 * 2 * std::mem::size_of::<u32>() as u128;
    if dense_lookup_bytes <= direct_dense_budget_bytes {
        return Ok(SignatureIndexLayout::Dense { max_index });
    }

    let used_indices = indices()
        .map(|index| index as usize)
        .collect::<HashSet<_>>();
    let compact_entry_count = used_indices.len() as u128;
    let compact_lookup_bytes =
        compact_entry_count * std::mem::size_of::<(&SignatureData, &PaperData)>() as u128;
    let compact_global_index_bytes = compact_entry_count * std::mem::size_of::<usize>() as u128;
    // hashbrown stores each u32->u32 remap entry plus control/capacity slack.
    // Sixteen bytes/entry is a conservative planning bound for this temporary
    // map on 64-bit targets; the permanent compact lookup is also accounted.
    let compact_hash_map_bytes = compact_entry_count * 16;
    let compact_remap_bytes = pair_count as u128 * compact_remap_bytes_per_pair as u128;
    let compact_peak_bytes = compact_remap_bytes
        + compact_global_index_bytes
        + compact_lookup_bytes.max(compact_hash_map_bytes);

    // Remapping adds a temporary hash map and, for borrowed arrays, two full
    // u32 buffers. Only pay that cost when the compact representation cuts the
    // peak index-layout memory by more than half.
    if compact_peak_bytes.saturating_mul(2) >= dense_lookup_bytes {
        return Ok(SignatureIndexLayout::Dense { max_index });
    }

    let mut global_indices = used_indices.into_iter().collect::<Vec<_>>();
    global_indices.sort_unstable();
    global_indices.shrink_to_fit();
    Ok(SignatureIndexLayout::Compact { global_indices })
}

impl LinkerPairDistanceAccumulator {
    fn new(row_count: usize) -> Self {
        Self {
            counts: vec![0_u32; row_count],
            sums: vec![0.0_f64; row_count],
            mins: vec![f64::INFINITY; row_count],
            top_distances: vec![f64::INFINITY; row_count * 5],
            hard_disallow_pair_count: 0,
        }
    }

    fn merge_from(&mut self, other: Self) {
        for row in 0..self.counts.len() {
            self.counts[row] = self.counts[row].saturating_add(other.counts[row]);
            self.sums[row] += other.sums[row];
            if other.mins[row] < self.mins[row] {
                self.mins[row] = other.mins[row];
            }
            let top_start = row * 5;
            for value in other.top_distances[top_start..top_start + 5].iter() {
                RustFeaturizer::update_top5_distance(
                    &mut self.top_distances[top_start..top_start + 5],
                    *value,
                );
            }
        }
        self.hard_disallow_pair_count = self
            .hard_disallow_pair_count
            .saturating_add(other.hard_disallow_pair_count);
    }
}

impl RustFeaturizer {
    fn constraints_block_upper_triangle_indexed_impl(
        &self,
        py: Python<'_>,
        block_signature_indices: Vec<u32>,
        start_offset: usize,
        max_pairs: Option<usize>,
        low_value: f64,
        high_value: f64,
        dont_merge_cluster_seeds: bool,
        incremental_dont_use_cluster_seeds: bool,
        num_threads: Option<usize>,
        suppress_orcid: bool,
        include_coordinates: bool,
        orcid_name_waiver: Option<(usize, f64)>,
    ) -> PyResult<(Vec<u32>, Vec<u32>, Vec<Option<f64>>)> {
        let orcid_name_waiver = checked_orcid_name_waiver(orcid_name_waiver)?;
        if block_signature_indices.len() <= 1 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }

        let signature_ids = self.signature_id_order();
        let signature_count = signature_ids.len();
        for signature_index in block_signature_indices.iter() {
            let global_idx = *signature_index as usize;
            if global_idx >= signature_count {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "block signature index out of range: index={} signature_count={}",
                    global_idx, signature_count
                )));
            }
        }

        let mut block_lookup: Vec<(&str, &SignatureData)> =
            Vec::with_capacity(block_signature_indices.len());
        for signature_index in block_signature_indices.iter() {
            let global_idx = *signature_index as usize;
            let signature_id = &signature_ids[global_idx];
            let signature = self
                .signatures
                .get(signature_id)
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(signature_id.clone()))?;
            block_lookup.push((signature_id.as_str(), signature));
        }

        let local_pairs = upper_triangle_pairs_for_range(
            block_lookup.len(),
            start_offset,
            max_pairs,
            num_threads,
        )?;
        if local_pairs.is_empty() {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }

        let (left_indices, right_indices) = if include_coordinates {
            (
                local_pairs.iter().map(|(left, _)| *left as u32).collect(),
                local_pairs.iter().map(|(_, right)| *right as u32).collect(),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let values = py.allow_threads(|| {
            let compute = || {
                let mut keys = self.constraint_keys(&block_lookup);
                if let (Some((min_full_names, max_conflict_share)), false) =
                    (orcid_name_waiver, suppress_orcid)
                {
                    keys.orcid_name_waivers = Self::orcid_name_waivers(
                        &keys,
                        &block_lookup,
                        min_full_names,
                        max_conflict_share,
                    );
                }
                local_pairs
                    .par_iter()
                    .map(|(left_idx, right_idx)| {
                        self.constraint_value_from_keys(
                            &keys,
                            *left_idx,
                            *right_idx,
                            low_value,
                            high_value,
                            dont_merge_cluster_seeds,
                            incremental_dont_use_cluster_seeds,
                            suppress_orcid,
                        )
                    })
                    .collect::<Vec<_>>()
            };
            install_with_optional_rayon_pool(num_threads, compute)
        });
        Ok((left_indices, right_indices, values))
    }

    fn cluster_seeds_disallow_index(&self) -> &HashMap<String, HashSet<String>> {
        self.cluster_seeds_disallow_index.get_or_init(|| {
            let mut index: HashMap<String, HashSet<String>> = HashMap::default();
            for (left, right) in self.cluster_seeds_disallow.iter() {
                index
                    .entry(left.clone())
                    .or_insert_with(HashSet::default)
                    .insert(right.clone());
            }
            index
        })
    }

    fn cluster_seeds_disallow_contains(&self, sig_id1: &str, sig_id2: &str) -> bool {
        let (left, right) = canonical_signature_pair_ref(sig_id1, sig_id2);
        self.cluster_seeds_disallow_index()
            .get(left)
            .is_some_and(|rights| rights.contains(right))
    }

    fn featurize_pair_data(
        &self,
        s1: &SignatureData,
        s2: &SignatureData,
        p1: &PaperData,
        p2: &PaperData,
    ) -> [f64; FULL_FEATURE_COUNT] {
        self.featurize_pair_data_with(s1, s2, p1, p2, true)
    }

    /// `featurize_pair_data`; without `model_only_features` the columns in
    /// `MODEL_ONLY_FEATURE_COLUMNS` stay NaN.
    #[inline(always)]
    fn featurize_pair_data_with(
        &self,
        s1: &SignatureData,
        s2: &SignatureData,
        p1: &PaperData,
        p2: &PaperData,
        model_only_features: bool,
    ) -> [f64; FULL_FEATURE_COUNT] {
        let names = name_only_features(s1, s2);
        self.featurize_pair_data_named(s1, s2, p1, p2, model_only_features, &names, None)
    }

    /// `featurize_pair_data_with` given the pair's `name_only_features`,
    /// which callers may reuse across pairs with the same names.
    /// `specter`, when given, is the pair's `specter_pair_feature`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn featurize_pair_data_named(
        &self,
        s1: &SignatureData,
        s2: &SignatureData,
        p1: &PaperData,
        p2: &PaperData,
        model_only_features: bool,
        names: &[f64; NAME_ONLY_COLUMNS.len()],
        specter: Option<f64>,
    ) -> [f64; FULL_FEATURE_COUNT] {
        let mut feats = [f64::NAN; FULL_FEATURE_COUNT];

        for (column, value) in NAME_ONLY_COLUMNS.iter().zip(names) {
            feats[*column] = *value;
        }
        feats[columns::MIDDLE_INITIALS_OVERLAP] =
            middle_initials_overlap_counts(&s1.middle_initial_counts, &s2.middle_initial_counts);

        feats[columns::AFFILIATION_OVERLAP] =
            counter_jaccard_data(&s1.affiliations, &s2.affiliations, f64::INFINITY);

        let (email_prefix, email_suffix) =
            match email_pair_parts(s1.email.as_deref(), s2.email.as_deref()) {
                Some(((p1, sfx1), (p2, sfx2))) => (
                    if p1 == p2 { 1.0 } else { 0.0 },
                    if sfx1 == sfx2 { 1.0 } else { 0.0 },
                ),
                None => (f64::NAN, f64::NAN),
            };
        feats[columns::EMAIL_PREFIX_EQUAL] = email_prefix;
        feats[columns::EMAIL_SUFFIX_EQUAL] = email_suffix;

        let coauthors = coauthors::coauthor_pair_features(
            &p1.coauthors,
            &s1.coauthors,
            &p2.coauthors,
            &s2.coauthors,
            &self.name_grams,
            model_only_features,
        );
        feats[columns::COAUTHOR_OVERLAP] = coauthors.block_overlap;
        feats[columns::COAUTHOR_SIMILARITY] = coauthors.gram_similarity;
        feats[columns::COAUTHOR_MATCH] = coauthors.name_match;

        feats[columns::VENUE_OVERLAP] = dense_counter_jaccard(&p1.venue_ngrams, &p2.venue_ngrams);
        feats[columns::YEAR_DIFF] = year_diff(p1.year, p2.year, self.legacy_paper_years);

        feats[columns::TITLE_OVERLAP_WORDS] =
            dense_counter_jaccard(&p1.title_words, &p2.title_words);
        if model_only_features {
            feats[columns::TITLE_OVERLAP_CHARS] =
                dense_counter_jaccard(&p1.title_chars, &p2.title_chars);
        }

        let english_or_unknown_count = {
            let mut count = 0i64;
            if let Some(l1) = p1.predicted_language.as_deref() {
                if l1 == "en" || l1 == "un" {
                    count += 1;
                }
            }
            if let Some(l2) = p2.predicted_language.as_deref() {
                if l2 == "en" || l2 == "un" {
                    count += 1;
                }
            }
            count
        };

        feats[columns::POSITION_DIFF] = position_diff(s1.position, s2.position);
        feats[columns::ABSTRACT_COUNT] = (p1.has_abstract as i64 + p2.has_abstract as i64) as f64;
        feats[columns::ENGLISH_COUNT] = english_or_unknown_count as f64;
        let same_lang = match (
            p1.predicted_language.as_deref(),
            p2.predicted_language.as_deref(),
        ) {
            (None, None) => true,
            (Some(a), Some(b)) => a == b,
            _ => false,
        };
        feats[columns::SAME_LANGUAGE] = if same_lang { 1.0 } else { 0.0 };
        feats[columns::LANGUAGE_RELIABILITY_MIN] =
            p1.language_reliability.min(p2.language_reliability);

        let counts = compute_name_counts_data(s1.name_counts.as_ref(), s2.name_counts.as_ref());
        feats[columns::FIRST_NAME_COUNT_MIN] = counts[0];
        feats[columns::LAST_FIRST_NAME_COUNT_MIN] = counts[1];
        feats[columns::LAST_NAME_COUNT_MIN] = counts[2];
        feats[columns::LAST_FIRST_INITIAL_COUNT_MIN] = counts[3];
        feats[columns::FIRST_NAME_COUNT_MAX] = counts[4];
        feats[columns::LAST_FIRST_NAME_COUNT_MAX] = counts[5];

        let specter_sim = specter.unwrap_or_else(|| specter_pair_feature(p1, p2));
        feats[columns::SPECTER_COSINE_SIM] = specter_sim;

        feats[columns::JOURNAL_OVERLAP] =
            dense_counter_jaccard(&p1.journal_ngrams, &p2.journal_ngrams);
        feats
    }

    /// The per-pair reference for `constraint_value_from_keys`.
    #[cfg(test)]
    fn constraint_value_from_records(
        &self,
        sig_id1: &str,
        sig_id2: &str,
        s1: &SignatureData,
        s2: &SignatureData,
        low_value: f64,
        high_value: f64,
        dont_merge_cluster_seeds: bool,
        incremental_dont_use_cluster_seeds: bool,
        suppress_orcid: bool,
    ) -> Option<f64> {
        if self.cluster_seeds_disallow_contains(sig_id1, sig_id2) {
            return Some(self.cluster_seed_disallow_value);
        }

        if !incremental_dont_use_cluster_seeds {
            if let (Some(c1), Some(c2)) = (
                self.cluster_seeds_require.get(sig_id1),
                self.cluster_seeds_require.get(sig_id2),
            ) {
                if c1 == c2 {
                    return Some(self.cluster_seed_require_value);
                }
            }
        }

        if dont_merge_cluster_seeds && !incremental_dont_use_cluster_seeds {
            if let (Some(c1), Some(c2)) = (
                self.cluster_seeds_require.get(sig_id1),
                self.cluster_seeds_require.get(sig_id2),
            ) {
                if c1 != c2 {
                    return Some(self.cluster_seed_disallow_value);
                }
            }
        }

        if !suppress_orcid {
            if let (Some(o1), Some(o2)) = (s1.orcid.as_deref(), s2.orcid.as_deref()) {
                if o1 == o2 {
                    return Some(low_value);
                }
            }
        }

        let last1 = s1.last_normalized.as_deref().unwrap_or("");
        let last2 = s2.last_normalized.as_deref().unwrap_or("");
        if !lasts_equivalent_for_constraint(last1, last2) {
            return Some(high_value);
        }

        let first1 = s1.first_normalized().unwrap_or("");
        let first2 = s2.first_normalized().unwrap_or("");
        // Incomplete or cross-script CJK given names keep the ordinary rules below.
        if let (Some(given1), Some(given2)) = (&s1.cjk_given_name, &s2.cjk_given_name) {
            if crate::constraints::cjk_given_names_comparable(given1, given2) {
                return (given1 != given2).then_some(high_value);
            }
        }
        // A joined-capitals middle ("Johanna IP") reads as initials; see
        // `constraints::spell_middle_tokens`.
        let spelled1 = crate::constraints::spelled_middle(
            s1.middle.as_deref().unwrap_or(""),
            s1.cjk_given_name.as_deref(),
        );
        let spelled2 = crate::constraints::spelled_middle(
            s2.middle.as_deref().unwrap_or(""),
            s2.cjk_given_name.as_deref(),
        );
        let middle1 = spelled1
            .as_deref()
            .unwrap_or(s1.middle.as_deref().unwrap_or(""));
        let middle2 = spelled2
            .as_deref()
            .unwrap_or(s2.middle.as_deref().unwrap_or(""));
        let ordinary = || {
            if !first1.is_empty() && !first2.is_empty() {
                if let (Some(c1), Some(c2)) = (first1.chars().next(), first2.chars().next()) {
                    if c1 != c2 {
                        return true;
                    }
                }
            }
            if !first_names_name_compatible(first1, first2, &self.name_tuples) {
                return true;
            }
            let (middle1_tokens, middle2_tokens) =
                constraint_middle_tokens(first1, middle1, first2, middle2);
            middle_names_conflict(&middle1_tokens, &middle2_tokens)
        };
        // A short given name may be joined initials ("Ka" for K. A.); see
        // `constraints::joined_initials_reconcile`.
        crate::constraints::joined_initials_reconcile(
            ordinary(),
            s1.cjk_given_name.as_deref(),
            s2.cjk_given_name.as_deref(),
            first1.split_whitespace().chain(middle1.split_whitespace()),
            first2.split_whitespace().chain(middle2.split_whitespace()),
        )
        .then_some(high_value)
    }

    /// Split the constraint inputs of `entries` once, for pairs among them.
    fn constraint_keys<'a>(
        &'a self,
        entries: &[(&'a str, &'a SignatureData)],
    ) -> ConstraintKeys<'a> {
        let names = entries
            .par_iter()
            .map(|(_, signature)| {
                ConstraintNameKey::new(
                    signature.first_normalized().unwrap_or(""),
                    signature.middle.as_deref().unwrap_or(""),
                    signature.last_normalized.as_deref().unwrap_or(""),
                    signature.cjk_given_name.as_deref(),
                )
            })
            .collect();
        let requires = if self.cluster_seeds_require.is_empty() {
            vec![None; entries.len()]
        } else {
            entries
                .iter()
                .map(|(signature_id, _)| self.cluster_seeds_require.get(*signature_id))
                .collect()
        };
        let in_disallow = if self.cluster_seeds_disallow.is_empty() {
            vec![false; entries.len()]
        } else {
            let members: HashSet<&str> = self
                .cluster_seeds_disallow
                .iter()
                .flat_map(|(left, right)| [left.as_str(), right.as_str()])
                .collect();
            entries
                .iter()
                .map(|(signature_id, _)| members.contains(signature_id))
                .collect()
        };
        let mut name_index: HashMap<NameConflictInputs<'a>, u32> = HashMap::default();
        let name_ids = entries
            .iter()
            .map(|(_, signature)| {
                let next = name_index.len() as u32;
                *name_index
                    .entry((
                        signature.first_normalized().unwrap_or(""),
                        signature.middle.as_deref().unwrap_or(""),
                        signature.last_normalized.as_deref().unwrap_or(""),
                        signature.cjk_given_name.as_deref(),
                    ))
                    .or_insert(next)
            })
            .collect();
        // Intern first names so the name-tuple lookup becomes a search in a
        // short sorted list instead of two string hashes per pair.
        let mut first_index: ahash::AHashMap<&str, u32> = ahash::AHashMap::default();
        let mut distinct_firsts: Vec<&str> = Vec::new();
        let first_ids = entries
            .iter()
            .map(|(_, signature)| {
                let first = signature.first_normalized().unwrap_or("");
                *first_index.entry(first).or_insert_with(|| {
                    distinct_firsts.push(first);
                    (distinct_firsts.len() - 1) as u32
                })
            })
            .collect();
        let first_aliases = distinct_firsts
            .iter()
            .map(|first| {
                let mut aliases: Vec<u32> = self
                    .name_tuples
                    .get(*first)
                    .map(|names| {
                        names
                            .iter()
                            .filter_map(|name| first_index.get(name.as_str()).copied())
                            .collect()
                    })
                    .unwrap_or_default();
                aliases.sort_unstable();
                aliases
            })
            .collect();
        ConstraintKeys {
            signature_ids: entries
                .iter()
                .map(|(signature_id, _)| *signature_id)
                .collect(),
            names,
            name_ids,
            orcids: entries
                .iter()
                .map(|(_, signature)| signature.orcid.as_deref())
                .collect(),
            requires,
            in_disallow,
            first_ids,
            first_aliases,
            orcid_name_waivers: None,
        }
    }

    /// Whether the name rules forbid entries `left` and `right` of `keys`.
    fn keyed_names_conflict(keys: &ConstraintKeys<'_>, left: usize, right: usize) -> bool {
        let first_id_2 = keys.first_ids[right];
        let aliases = &keys.first_aliases[keys.first_ids[left] as usize];
        constraint_names_conflict(&keys.names[left], &keys.names[right], || {
            aliases.binary_search(&first_id_2).is_ok()
        })
    }

    /// Find the name conflicts that an ORCID's own mentions disprove.
    ///
    /// A mention with an ORCID loses its name conflict with a mention without
    /// one when all of these hold. Its name conflicts with other mentions of
    /// its ORCID. The outside name does not conflict with at least
    /// `ORCID_WAIVER_MIN_SECOND_FORM_MENTIONS` of those. The outside name conflicts with at most `max_conflict_share`
    /// of the ORCID's mentions with a full first name, of which the ORCID has
    /// at least `min_full_names`. The pair then gets its model distance.
    /// Seeds and equal ORCIDs keep precedence.
    fn orcid_name_waivers(
        keys: &ConstraintKeys<'_>,
        entries: &[(&str, &SignatureData)],
        min_full_names: usize,
        max_conflict_share: f64,
    ) -> Option<OrcidNameWaivers> {
        let mut groups: ahash::AHashMap<&str, Vec<usize>> = ahash::AHashMap::default();
        let mut has_outside = false;
        for (entry, orcid) in keys.orcids.iter().enumerate() {
            match orcid {
                Some(orcid) => groups.entry(*orcid).or_default().push(entry),
                None => has_outside = true,
            }
        }
        groups.retain(|_, members| members.len() >= min_full_names.max(2));
        if groups.is_empty() || !has_outside {
            return None;
        }
        // Mentions with one name share every name verdict, so verdicts are
        // found once per pair of distinct names.
        let mut name_index = ahash::AHashMap::default();
        let mut name_entry: Vec<usize> = Vec::new();
        let name_ids: Vec<u32> = entries
            .iter()
            .enumerate()
            .map(|(entry, (_, signature))| {
                let name = (
                    signature.first_normalized().unwrap_or(""),
                    signature.middle.as_deref().unwrap_or(""),
                    signature.last_normalized.as_deref().unwrap_or(""),
                    signature.cjk_given_name.as_deref(),
                );
                *name_index.entry(name).or_insert_with(|| {
                    name_entry.push(entry);
                    (name_entry.len() - 1) as u32
                })
            })
            .collect();
        let conflict = |name_1: u32, name_2: u32| {
            let (entry_1, entry_2) = (name_entry[name_1 as usize], name_entry[name_2 as usize]);
            name_1 != name_2
                && Self::keyed_names_conflict(keys, entry_1.min(entry_2), entry_1.max(entry_2))
        };
        let outside_names: Vec<u32> = (0..entries.len())
            .map(|entry| match keys.orcids[entry] {
                Some(_) => u32::MAX,
                None => name_ids[entry],
            })
            .collect();
        let mut outside_distinct: Vec<u32> = outside_names
            .iter()
            .copied()
            .filter(|&name| name != u32::MAX)
            .collect();
        outside_distinct.sort_unstable();
        outside_distinct.dedup();
        // First-member order keeps the slots the same from run to run.
        let mut groups: Vec<Vec<usize>> = groups.into_values().collect();
        groups.sort_unstable_by_key(|members| members[0]);
        // Per ORCID: each odd name with the outside names it stops forbidding.
        let waived: Vec<Vec<(u32, Vec<u32>)>> = groups
            .par_iter()
            .map(|members| {
                let mut names: Vec<u32> = members.iter().map(|&member| name_ids[member]).collect();
                names.sort_unstable();
                names.dedup();
                if names.len() < 2 {
                    // One name cannot conflict with itself.
                    return Vec::new();
                }
                // A signature listed twice is one mention.
                let mut seen: ahash::AHashSet<&str> = ahash::AHashSet::default();
                let mut counts = vec![0usize; names.len()];
                let mut full_counts = vec![0usize; names.len()];
                let mut full_total = 0usize;
                for &member in members {
                    if seen.insert(keys.signature_ids[member]) {
                        let position = names.binary_search(&name_ids[member]).unwrap();
                        counts[position] += 1;
                        if has_full_first_name(entries[member].1) {
                            full_counts[position] += 1;
                            full_total += 1;
                        }
                    }
                }
                if full_total < min_full_names {
                    return Vec::new();
                }
                let inner: Vec<Vec<bool>> = names
                    .iter()
                    .map(|&name| names.iter().map(|&other| conflict(name, other)).collect())
                    .collect();
                let odd: Vec<usize> = (0..names.len())
                    .filter(|&position| inner[position].iter().any(|&conflicts| conflicts))
                    .collect();
                if odd.is_empty() {
                    // Skip the scan of outside names: nothing can be waived.
                    return Vec::new();
                }
                let mut fits: Vec<Vec<u32>> = vec![Vec::new(); odd.len()];
                let mut against = vec![false; names.len()];
                for &outside in &outside_distinct {
                    let mut conflicting = 0usize;
                    for (position, &name) in names.iter().enumerate() {
                        against[position] = conflict(outside, name);
                        if against[position] {
                            conflicting += full_counts[position];
                        }
                    }
                    if conflicting as f64 > max_conflict_share * full_total as f64 {
                        continue;
                    }
                    for (fit, &position) in fits.iter_mut().zip(&odd) {
                        // The ORCID must show names that the outside name fits
                        // and the odd name does not.
                        if against[position]
                            && (0..names.len())
                                .filter(|&other| inner[position][other] && !against[other])
                                .map(|other| counts[other])
                                .sum::<usize>()
                                >= ORCID_WAIVER_MIN_SECOND_FORM_MENTIONS
                        {
                            fit.push(outside);
                        }
                    }
                }
                odd.into_iter()
                    .zip(fits)
                    .filter(|(_, fit)| !fit.is_empty())
                    .map(|(position, fit)| (names[position], fit))
                    .collect()
            })
            .collect();
        let mut contradicted = vec![u32::MAX; entries.len()];
        let mut fitting: Vec<Vec<u32>> = Vec::new();
        for (members, odd_names) in groups.iter().zip(waived) {
            for (name, fit) in odd_names {
                for &member in members {
                    if name_ids[member] == name {
                        contradicted[member] = fitting.len() as u32;
                    }
                }
                fitting.push(fit);
            }
        }
        (!fitting.is_empty()).then_some(OrcidNameWaivers {
            contradicted,
            outside_names,
            fitting,
        })
    }

    /// `constraint_value_from_records` for entries `left` and `right` of `keys`.
    fn constraint_value_from_keys(
        &self,
        keys: &ConstraintKeys<'_>,
        left: usize,
        right: usize,
        low_value: f64,
        high_value: f64,
        dont_merge_cluster_seeds: bool,
        incremental_dont_use_cluster_seeds: bool,
        suppress_orcid: bool,
    ) -> Option<f64> {
        self.constraint_value_from_keys_with(
            keys,
            left,
            right,
            low_value,
            high_value,
            dont_merge_cluster_seeds,
            incremental_dont_use_cluster_seeds,
            suppress_orcid,
            || Self::keyed_names_conflict(keys, left, right),
        )
    }

    /// `constraint_value_from_keys` with `names_conflict` standing in for
    /// `keyed_names_conflict(keys, left, right)`, such as a memoized lookup.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn constraint_value_from_keys_with(
        &self,
        keys: &ConstraintKeys<'_>,
        left: usize,
        right: usize,
        low_value: f64,
        high_value: f64,
        dont_merge_cluster_seeds: bool,
        incremental_dont_use_cluster_seeds: bool,
        suppress_orcid: bool,
        names_conflict: impl FnOnce() -> bool,
    ) -> Option<f64> {
        if keys.in_disallow[left]
            && keys.in_disallow[right]
            && self.cluster_seeds_disallow_contains(
                keys.signature_ids[left],
                keys.signature_ids[right],
            )
        {
            return Some(self.cluster_seed_disallow_value);
        }
        if !incremental_dont_use_cluster_seeds {
            if let (Some(c1), Some(c2)) = (keys.requires[left], keys.requires[right]) {
                if c1 == c2 {
                    return Some(self.cluster_seed_require_value);
                }
                if dont_merge_cluster_seeds {
                    return Some(self.cluster_seed_disallow_value);
                }
            }
        }
        if !suppress_orcid {
            if let (Some(o1), Some(o2)) = (keys.orcids[left], keys.orcids[right]) {
                if o1 == o2 {
                    return Some(low_value);
                }
            }
        }
        if names_conflict() {
            // Waivers rest on ORCIDs, so hidden ORCIDs waive nothing.
            let waived = !suppress_orcid
                && keys
                    .orcid_name_waivers
                    .as_ref()
                    .is_some_and(|waivers| waivers.waives(left, right));
            if !waived {
                return Some(high_value);
            }
        }
        None
    }

    /// Constraint keys for the signatures that `pairs` index, and each global
    /// index's slot in them (`u32::MAX` when unused).
    fn constraint_keys_for_pairs<'a>(
        &'a self,
        signature_ids: &'a [String],
        pairs: impl Iterator<Item = (u32, u32)>,
    ) -> PyResult<(ConstraintKeys<'a>, Vec<u32>)> {
        let mut slots = vec![u32::MAX; signature_ids.len()];
        let mut entries: Vec<(&'a str, &'a SignatureData)> = Vec::new();
        for (left, right) in pairs {
            for index in [left as usize, right as usize] {
                if slots[index] == u32::MAX {
                    let signature_id = &signature_ids[index];
                    let signature = self.signatures.get(signature_id).ok_or_else(|| {
                        pyo3::exceptions::PyKeyError::new_err(signature_id.clone())
                    })?;
                    slots[index] = entries.len() as u32;
                    entries.push((signature_id.as_str(), signature));
                }
            }
        }
        Ok((self.constraint_keys(&entries), slots))
    }

    fn signature_id_order(&self) -> &[String] {
        // A view keeps a subset of the ids over the shared signature map.
        debug_assert!(self.signature_ids.len() <= self.signatures.len());
        self.signature_ids.as_slice()
    }

    fn full_feature_count(&self) -> usize {
        FULL_FEATURE_COUNT
    }

    fn signature_paper_entry(&self, index: usize) -> PyResult<(&SignatureData, &PaperData)> {
        let signature_ids = self.signature_id_order();
        let signature_id = &signature_ids[index];
        let signature = self
            .signatures
            .get(signature_id)
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(signature_id.clone()))?;
        let paper = self
            .papers
            .get(&signature.paper_id)
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(signature.paper_id.to_string()))?;
        Ok((signature, paper))
    }

    fn dense_signature_paper_lookup(
        &self,
        max_index: usize,
        indices: impl Iterator<Item = u32>,
    ) -> PyResult<Vec<Option<(&SignatureData, &PaperData)>>> {
        let mut used = vec![false; max_index + 1];
        let mut any_used = false;
        for raw_index in indices {
            used[raw_index as usize] = true;
            any_used = true;
        }
        if !any_used {
            return Ok(Vec::new());
        }
        // Two string hashes per signature; resolve them on the caller's pool.
        used.par_iter()
            .enumerate()
            .map(|(index, used)| {
                if *used {
                    self.signature_paper_entry(index).map(Some)
                } else {
                    Ok(None)
                }
            })
            .collect()
    }

    fn compact_signature_paper_lookup(
        &self,
        global_indices: &[usize],
    ) -> PyResult<Vec<(&SignatureData, &PaperData)>> {
        global_indices
            .par_iter()
            .map(|index| self.signature_paper_entry(*index))
            .collect()
    }

    fn adaptive_signature_paper_lookup_for_indices(
        &self,
        left_indices: &[u32],
        right_indices: &[u32],
    ) -> PyResult<BorrowedSignaturePaperLookup<'_>> {
        let selection = select_signature_index_layout(
            self.signature_id_order().len(),
            left_indices.len(),
            || left_indices.iter().chain(right_indices.iter()).copied(),
            2 * std::mem::size_of::<u32>(),
        )
        .map_err(pyo3::exceptions::PyIndexError::new_err)?;
        match selection {
            SignatureIndexLayout::Dense { max_index } => Ok(BorrowedSignaturePaperLookup::Dense(
                self.dense_signature_paper_lookup(
                    max_index,
                    left_indices.iter().chain(right_indices.iter()).copied(),
                )?,
            )),
            SignatureIndexLayout::Compact { global_indices } => {
                let global_to_local = global_indices
                    .iter()
                    .enumerate()
                    .map(|(local_index, global_index)| (*global_index as u32, local_index as u32))
                    .collect::<ahash::AHashMap<_, _>>();
                let remap = |index: &u32| {
                    *global_to_local
                        .get(index)
                        .expect("validated used signature index must have a compact index")
                };
                let remapped_left = left_indices.par_iter().map(remap).collect();
                let remapped_right = right_indices.par_iter().map(remap).collect();
                drop(global_to_local);
                let lookup = self.compact_signature_paper_lookup(&global_indices)?;
                Ok(BorrowedSignaturePaperLookup::Compact {
                    lookup,
                    left_indices: remapped_left,
                    right_indices: remapped_right,
                })
            }
        }
    }

    fn adaptive_signature_paper_lookup_for_pair_tuples(
        &self,
        pairs: &mut [(u32, u32)],
    ) -> PyResult<OwnedSignaturePaperLookup<'_>> {
        let selection = select_signature_index_layout(
            self.signature_id_order().len(),
            pairs.len(),
            || pairs.iter().flat_map(|(left, right)| [*left, *right]),
            0,
        )
        .map_err(pyo3::exceptions::PyIndexError::new_err)?;
        match selection {
            SignatureIndexLayout::Dense { max_index } => Ok(OwnedSignaturePaperLookup::Dense(
                self.dense_signature_paper_lookup(
                    max_index,
                    pairs.iter().flat_map(|(left, right)| [*left, *right]),
                )?,
            )),
            SignatureIndexLayout::Compact { global_indices } => {
                let global_to_local = global_indices
                    .iter()
                    .enumerate()
                    .map(|(local_index, global_index)| (*global_index as u32, local_index as u32))
                    .collect::<ahash::AHashMap<_, _>>();
                pairs.par_iter_mut().for_each(|(left, right)| {
                    *left = *global_to_local
                        .get(left)
                        .expect("validated left signature index must have a compact index");
                    *right = *global_to_local
                        .get(right)
                        .expect("validated right signature index must have a compact index");
                });
                drop(global_to_local);
                Ok(OwnedSignaturePaperLookup::Compact(
                    self.compact_signature_paper_lookup(&global_indices)?,
                ))
            }
        }
    }

    fn featurize_pair_index_matrix<'data, Lookup>(
        &'data self,
        pairs: &[(u32, u32)],
        indices: &[usize],
        nan_value: f64,
        lookup: &Lookup,
    ) -> Vec<f64>
    where
        Lookup: Fn(u32) -> (&'data SignatureData, &'data PaperData) + Sync,
    {
        let out_cols = indices.len();
        let mut buffer = vec![0.0_f64; pairs.len() * out_cols];
        buffer
            .par_chunks_mut(out_cols)
            .zip(pairs.par_iter())
            .for_each(|(out_row, (left_idx, right_idx))| {
                let (s1, p1) = lookup(*left_idx);
                let (s2, p2) = lookup(*right_idx);
                let row = self.featurize_pair_data(s1, s2, p1, p2);
                for (dest, idx) in out_row.iter_mut().zip(indices.iter()) {
                    let mut value = row[*idx];
                    if value.is_nan() && !nan_value.is_nan() {
                        value = nan_value;
                    }
                    *dest = value;
                }
            });
        buffer
    }

    fn featurize_pair_index_arrays_matrix<'data, Lookup>(
        &'data self,
        left_indices: &[u32],
        right_indices: &[u32],
        indices: &[usize],
        nan_value: f64,
        lookup: &Lookup,
    ) -> Vec<f64>
    where
        Lookup: Fn(u32) -> (&'data SignatureData, &'data PaperData) + Sync,
    {
        let out_cols = indices.len();
        let mut buffer = vec![0.0_f64; left_indices.len() * out_cols];
        if out_cols == 0 {
            return buffer;
        }
        buffer
            .par_chunks_mut(out_cols)
            .zip(left_indices.par_iter().zip(right_indices.par_iter()))
            .for_each(|(out_row, (left_idx, right_idx))| {
                let (s1, p1) = lookup(*left_idx);
                let (s2, p2) = lookup(*right_idx);
                let row = self.featurize_pair_data(s1, s2, p1, p2);
                for (dest, idx) in out_row.iter_mut().zip(indices.iter()) {
                    let mut value = row[*idx];
                    if value.is_nan() && !nan_value.is_nan() {
                        value = nan_value;
                    }
                    *dest = value;
                }
            });
        buffer
    }

    fn aggregate_pair_index_arrays<'data, Lookup>(
        &'data self,
        left_indices: &[u32],
        right_indices: &[u32],
        owner_row_indices: &[u32],
        row_ranges: Option<&[PairAggregateRowRange]>,
        row_count: usize,
        aggregate_indices: &[usize],
        nan_value: f64,
        lookup: &Lookup,
    ) -> PairAggregateBuffers
    where
        Lookup: Fn(u32) -> (&'data SignatureData, &'data PaperData) + Sync,
    {
        match row_ranges {
            Some(ranges) => self.aggregate_pair_index_arrays_grouped(
                left_indices,
                right_indices,
                ranges,
                row_count,
                aggregate_indices,
                nan_value,
                lookup,
            ),
            None => self.aggregate_pair_index_arrays_sequential(
                left_indices,
                right_indices,
                owner_row_indices,
                row_count,
                aggregate_indices,
                nan_value,
                lookup,
            ),
        }
    }

    /// Featurize index-array pairs tile by tile, score the unlabeled ones, and
    /// keep every pair's aggregate feature values.
    ///
    /// Returns the model distances, `0.0` for labeled pairs, and the raw
    /// aggregate values laid out `aggregate_stride` per pair. Scoring equals
    /// `_predict_pairwise_model_distances`: the main booster's class-0
    /// probability, averaged with the nameless booster's when one is given.
    #[allow(clippy::too_many_arguments)]
    fn score_linker_pairs_tiled<'data, Lookup>(
        &'data self,
        left_indices: &[u32],
        right_indices: &[u32],
        labels: Option<&[f64]>,
        main_indices: &[usize],
        main: &RustLightGBMBooster,
        nameless: Option<(&[usize], &RustLightGBMBooster)>,
        aggregate_indices: &[usize],
        aggregate_stride: usize,
        nan_value: f64,
        lookup: &Lookup,
    ) -> (Vec<f64>, Vec<f64>)
    where
        Lookup: Fn(u32) -> (&'data SignatureData, &'data PaperData) + Sync,
    {
        let pair_count = left_indices.len();
        let tile = FUSED_SCORING_TILE;
        let main_cols = main_indices.len();
        let nameless_cols = nameless.map_or(0, |(indices, _)| indices.len());
        let (main_spec, nameless_spec) = pair_scoring_specializations(main_indices, main, nameless);
        let aggregate_cols = aggregate_indices.len();
        // A labeled pair needs only its aggregate columns; skip the costly
        // columns only the models read, unless an aggregate reads them.
        let labeled_pairs_skip_model_only = !aggregate_indices
            .iter()
            .any(|index| MODEL_ONLY_FEATURE_COLUMNS.contains(index));
        let mut distances = vec![0.0f64; pair_count];
        let mut aggregate_values = vec![0.0f64; pair_count * aggregate_stride];
        distances
            .par_chunks_mut(tile)
            .zip(aggregate_values.par_chunks_mut(tile * aggregate_stride))
            .enumerate()
            .for_each_init(
                || {
                    (
                        vec![0.0f64; tile * main_cols],
                        vec![0.0f64; tile * nameless_cols],
                        Vec::<usize>::with_capacity(tile),
                        PairNameMemo::default(),
                        Vec::<f64>::with_capacity(tile),
                    )
                },
                |(main_tile, nameless_tile, scored_rows, memo, specter_values),
                 (tile_index, (distance_tile, aggregate_tile))| {
                    scored_rows.clear();
                    // SPECTER first, apart from the other features, so the
                    // tile's vectors stay cached across its pairs.
                    let tile_start = tile_index * tile;
                    specter_values.clear();
                    specter_values.extend((tile_start..tile_start + distance_tile.len()).map(
                        |pair_offset| {
                            specter_pair_feature(
                                lookup(left_indices[pair_offset]).1,
                                lookup(right_indices[pair_offset]).1,
                            )
                        },
                    ));
                    for row in 0..distance_tile.len() {
                        let pair_offset = tile_index * tile + row;
                        let (s1, p1) = lookup(left_indices[pair_offset]);
                        let (s2, p2) = lookup(right_indices[pair_offset]);
                        // A labeled pair takes its label as the distance downstream.
                        let labeled = labels.is_some_and(|values| !values[pair_offset].is_nan());
                        let names = memo.features(s1, s2);
                        let features = self.featurize_pair_data_named(
                            s1,
                            s2,
                            p1,
                            p2,
                            !(labeled && labeled_pairs_skip_model_only),
                            &names,
                            Some(specter_values[row]),
                        );
                        let aggregate_row = &mut aggregate_tile
                            [row * aggregate_stride..row * aggregate_stride + aggregate_cols];
                        for (dest, index) in aggregate_row.iter_mut().zip(aggregate_indices.iter())
                        {
                            *dest = features[*index];
                        }
                        if labeled {
                            continue;
                        }
                        let scored = scored_rows.len();
                        scored_rows.push(row);
                        let main_row = &mut main_tile[scored * main_cols..(scored + 1) * main_cols];
                        for (dest, index) in main_row.iter_mut().zip(main_indices.iter()) {
                            *dest = model_input(features[*index], nan_value);
                        }
                        if let Some((indices, _)) = nameless {
                            let nameless_row = &mut nameless_tile
                                [scored * nameless_cols..(scored + 1) * nameless_cols];
                            for (dest, index) in nameless_row.iter_mut().zip(indices.iter()) {
                                *dest = model_input(features[*index], nan_value);
                            }
                        }
                    }
                    let scored = scored_rows.len();
                    if scored == 0 {
                        return;
                    }
                    let main_positive = main.probabilities_specialized(
                        &main_tile[..scored * main_cols],
                        main_cols,
                        main_spec.as_ref(),
                    );
                    match nameless {
                        Some((_, booster)) => {
                            let nameless_positive = booster.probabilities_specialized(
                                &nameless_tile[..scored * nameless_cols],
                                nameless_cols,
                                nameless_spec.as_ref(),
                            );
                            for (position, row) in scored_rows.iter().enumerate() {
                                distance_tile[*row] = ((1.0 - main_positive[position])
                                    + (1.0 - nameless_positive[position]))
                                    / 2.0;
                            }
                        }
                        None => {
                            for (position, row) in scored_rows.iter().enumerate() {
                                distance_tile[*row] = 1.0 - main_positive[position];
                            }
                        }
                    }
                },
            );
        (distances, aggregate_values)
    }

    fn pair_aggregate_row_ranges(owner_row_indices: &[u32]) -> Option<Vec<PairAggregateRowRange>> {
        if owner_row_indices.is_empty() {
            return Some(Vec::new());
        }
        let mut ranges = Vec::new();
        let mut start = 0usize;
        let mut previous = owner_row_indices[0];
        for (offset, row_index) in owner_row_indices.iter().enumerate().skip(1) {
            if *row_index < previous {
                return None;
            }
            if *row_index != previous {
                ranges.push(PairAggregateRowRange {
                    row_offset: previous as usize,
                    start,
                    stop: offset,
                });
                start = offset;
                previous = *row_index;
            }
        }
        ranges.push(PairAggregateRowRange {
            row_offset: previous as usize,
            start,
            stop: owner_row_indices.len(),
        });
        Some(ranges)
    }

    fn empty_pair_aggregate_buffers(
        row_count: usize,
        aggregate_cols: usize,
    ) -> PairAggregateBuffers {
        PairAggregateBuffers {
            counts: vec![0_u32; row_count],
            valid_counts: vec![0_u64; row_count * aggregate_cols],
            sums: vec![0.0_f64; row_count * aggregate_cols],
            mins: vec![f64::INFINITY; row_count * aggregate_cols],
            maxs: vec![f64::NEG_INFINITY; row_count * aggregate_cols],
        }
    }

    fn update_pair_aggregate_cell(
        valid_count: &mut u64,
        sum: &mut f64,
        min: &mut f64,
        max: &mut f64,
        mut value: f64,
        nan_value: f64,
    ) {
        if value.is_nan() {
            if nan_value.is_nan() {
                return;
            }
            value = nan_value;
        }
        *valid_count = valid_count.saturating_add(1);
        *sum += value;
        if value < *min {
            *min = value;
        }
        if value > *max {
            *max = value;
        }
    }

    fn aggregate_pair_index_arrays_grouped<'data, Lookup>(
        &'data self,
        left_indices: &[u32],
        right_indices: &[u32],
        row_ranges: &[PairAggregateRowRange],
        row_count: usize,
        aggregate_indices: &[usize],
        nan_value: f64,
        lookup: &Lookup,
    ) -> PairAggregateBuffers
    where
        Lookup: Fn(u32) -> (&'data SignatureData, &'data PaperData) + Sync,
    {
        let aggregate_cols = aggregate_indices.len();
        let mut out = Self::empty_pair_aggregate_buffers(row_count, aggregate_cols);
        if aggregate_cols == 0 {
            for range in row_ranges.iter() {
                out.counts[range.row_offset] =
                    (range.stop - range.start).min(u32::MAX as usize) as u32;
            }
            return out;
        }

        let group_count = row_ranges.len();
        let mut group_counts = vec![0_u32; group_count];
        let mut group_valid_counts = vec![0_u64; group_count * aggregate_cols];
        let mut group_sums = vec![0.0_f64; group_count * aggregate_cols];
        let mut group_mins = vec![f64::INFINITY; group_count * aggregate_cols];
        let mut group_maxs = vec![f64::NEG_INFINITY; group_count * aggregate_cols];
        group_counts
            .par_iter_mut()
            .zip(group_valid_counts.par_chunks_mut(aggregate_cols))
            .zip(group_sums.par_chunks_mut(aggregate_cols))
            .zip(group_mins.par_chunks_mut(aggregate_cols))
            .zip(group_maxs.par_chunks_mut(aggregate_cols))
            .zip(row_ranges.par_iter())
            .for_each(
                |(((((count, valid_counts_row), sums_row), mins_row), maxs_row), range)| {
                    for pair_offset in range.start..range.stop {
                        *count = count.saturating_add(1);
                        let (s1, p1) = lookup(left_indices[pair_offset]);
                        let (s2, p2) = lookup(right_indices[pair_offset]);
                        let row = self.featurize_pair_data(s1, s2, p1, p2);
                        for (aggregate_position, feature_index) in
                            aggregate_indices.iter().enumerate()
                        {
                            Self::update_pair_aggregate_cell(
                                &mut valid_counts_row[aggregate_position],
                                &mut sums_row[aggregate_position],
                                &mut mins_row[aggregate_position],
                                &mut maxs_row[aggregate_position],
                                row[*feature_index],
                                nan_value,
                            );
                        }
                    }
                },
            );

        for (group_offset, range) in row_ranges.iter().enumerate() {
            out.counts[range.row_offset] = group_counts[group_offset];
            let source_start = group_offset * aggregate_cols;
            let target_start = range.row_offset * aggregate_cols;
            out.valid_counts[target_start..target_start + aggregate_cols]
                .copy_from_slice(&group_valid_counts[source_start..source_start + aggregate_cols]);
            out.sums[target_start..target_start + aggregate_cols]
                .copy_from_slice(&group_sums[source_start..source_start + aggregate_cols]);
            out.mins[target_start..target_start + aggregate_cols]
                .copy_from_slice(&group_mins[source_start..source_start + aggregate_cols]);
            out.maxs[target_start..target_start + aggregate_cols]
                .copy_from_slice(&group_maxs[source_start..source_start + aggregate_cols]);
        }
        out
    }

    fn aggregate_pair_index_arrays_sequential<'data, Lookup>(
        &'data self,
        left_indices: &[u32],
        right_indices: &[u32],
        owner_row_indices: &[u32],
        row_count: usize,
        aggregate_indices: &[usize],
        nan_value: f64,
        lookup: &Lookup,
    ) -> PairAggregateBuffers
    where
        Lookup: Fn(u32) -> (&'data SignatureData, &'data PaperData) + Sync,
    {
        let aggregate_cols = aggregate_indices.len();
        let mut out = Self::empty_pair_aggregate_buffers(row_count, aggregate_cols);
        if aggregate_cols == 0 {
            for row_index in owner_row_indices.iter() {
                out.counts[*row_index as usize] = out.counts[*row_index as usize].saturating_add(1);
            }
            return out;
        }

        for (pair_offset, row_index) in owner_row_indices.iter().enumerate() {
            let row_offset = *row_index as usize;
            out.counts[row_offset] = out.counts[row_offset].saturating_add(1);
            let aggregate_row_start = row_offset * aggregate_cols;
            let (s1, p1) = lookup(left_indices[pair_offset]);
            let (s2, p2) = lookup(right_indices[pair_offset]);
            let row = self.featurize_pair_data(s1, s2, p1, p2);
            for (aggregate_position, feature_index) in aggregate_indices.iter().enumerate() {
                let stats_index = aggregate_row_start + aggregate_position;
                Self::update_pair_aggregate_cell(
                    &mut out.valid_counts[stats_index],
                    &mut out.sums[stats_index],
                    &mut out.mins[stats_index],
                    &mut out.maxs[stats_index],
                    row[*feature_index],
                    nan_value,
                );
            }
        }
        out
    }

    fn update_top5_distance(row: &mut [f64], value: f64) {
        if value >= row[4] {
            return;
        }
        row[4] = value;
        row.sort_by(|left, right| left.total_cmp(right));
    }
}

/// Borrowed paper rows from the planner's seed state, query window or prefetch.
pub(crate) struct BorrowedFeaturizerPaper<'a> {
    pub(crate) id: &'a str,
    pub(crate) paper: &'a RawArrowPaper,
    pub(crate) authors: Option<&'a Vec<(i64, String)>>,
    pub(crate) specter: Option<&'a arrow::buffer::ScalarBuffer<f32>>,
}

/// Raw rows of the signatures and papers one featurizer covers.
pub(crate) enum RawFeaturizerRows<'a> {
    Arrow {
        signatures: HashMap<String, RawArrowSignature>,
        papers: HashMap<String, RawArrowPaper>,
        authors_by_paper: HashMap<String, Vec<(i64, String)>>,
        specter_by_paper: HashMap<String, arrow::buffer::ScalarBuffer<f32>>,
        needed_paper_ids: HashSet<String>,
    },
    Planner {
        signatures: Vec<&'a RawArrowSignature>,
        papers: Vec<BorrowedFeaturizerPaper<'a>>,
        unidecode_char_map: &'a HashMap<char, String>,
    },
}

fn stage_raw_signature(
    id: &str,
    signature: &RawArrowSignature,
    use_orcid_id: bool,
) -> PyResult<StageSignatureInput> {
    let position = signature.position.ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "signatures Arrow author_position is null for signature_id '{id}'"
        ))
    })?;
    Ok(StageSignatureInput {
        sig_id: id.to_owned(),
        paper_id: signature.paper_id.clone(),
        raw_first: signature.author_first.clone(),
        raw_middle: signature.author_middle.clone(),
        raw_last: signature.author_last.clone(),
        email: signature.email.clone(),
        position,
        affiliation_values: signature.affiliations.clone(),
        orcid: if use_orcid_id {
            signature.orcid.clone()
        } else {
            None
        },
    })
}

fn stage_raw_paper(
    id: &str,
    paper: &RawArrowPaper,
    authors: Vec<(i64, String)>,
) -> PyResult<StagePaperInput> {
    let (predicted_language, language_reliability) = if paper.predicted_language.is_some() {
        paper.is_reliable.ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "papers Arrow predicted_language requires is_reliable for paper_id {id:?}"
            ))
        })?;
        let reliability = paper.language_reliability.ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "papers Arrow predicted_language requires language_reliability for paper_id {id:?}"
            ))
        })?;
        (paper.predicted_language.clone(), reliability)
    } else {
        let audit = detect_language_compat(&paper.title);
        (Some(audit.predicted_language), audit.language_reliability)
    };
    Ok(StagePaperInput {
        paper_id: id.to_owned(),
        raw_title: paper.title.clone(),
        raw_venue: paper.venue.clone(),
        raw_journal: paper.journal_name.clone(),
        raw_authors: authors,
        // Preserve source stamps for the historical year-gap placement rule.
        year: paper.year,
        has_abstract: paper.has_abstract,
        predicted_language,
        language_reliability,
    })
}

impl RustFeaturizer {
    /// Seed constraints of the selected signatures, read from request sidecars.
    pub(crate) fn read_seed_constraints(
        cluster_seeds_path: Option<&str>,
        cluster_seed_disallows_path: Option<&str>,
        selected_signature_id_set: &HashSet<String>,
        num_threads: Option<usize>,
    ) -> PyResult<(HashMap<String, ClusterId>, HashSet<(String, String)>)> {
        let mut cluster_seeds_require = HashMap::<String, ClusterId>::default();
        if let Some(path) = cluster_seeds_path {
            let (_component_order, members_by_component) = read_raw_arrow_cluster_seeds(path)?;
            // A request's sidecar lists every seed of its block; select on the pool.
            // Each signature has one component, so insertion order does not matter.
            let selected: Vec<(String, ClusterId)> =
                install_with_optional_rayon_pool(num_threads, || {
                    members_by_component
                        .into_par_iter()
                        .flat_map_iter(|(component_key, members)| {
                            members
                                .into_iter()
                                .filter(|signature_id| {
                                    selected_signature_id_set.contains(signature_id)
                                })
                                .map(move |signature_id| {
                                    (signature_id, ClusterId::Str(component_key.clone()))
                                })
                        })
                        .collect()
                });
            cluster_seeds_require.reserve(selected.len());
            cluster_seeds_require.extend(selected);
        }
        let mut cluster_seeds_disallow = HashSet::<(String, String)>::default();
        if let Some(path) = cluster_seed_disallows_path {
            for (left, right) in read_raw_arrow_cluster_seed_disallows(path)? {
                if selected_signature_id_set.contains(&left)
                    && selected_signature_id_set.contains(&right)
                {
                    cluster_seeds_disallow.insert((left, right));
                }
            }
        }
        Ok((cluster_seeds_require, cluster_seeds_disallow))
    }

    /// Builds a featurizer from raw rows of exactly `signature_ids` and their
    /// papers. `from_arrow_dataset` reads the rows; a planner that already holds
    /// them passes them in, so both build identical featurizers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_raw_rows(
        py: Python<'_>,
        mut rows: RawFeaturizerRows<'_>,
        signature_ids: Vec<String>,
        cluster_seeds_require: HashMap<String, ClusterId>,
        cluster_seeds_disallow: HashSet<(String, String)>,
        raw_name_counts: RawNameCountMaps,
        name_tuples: Option<&Bound<'_, PyAny>>,
        preprocess: bool,
        cluster_seed_require_value: f64,
        cluster_seed_disallow_value: f64,
        num_threads: Option<usize>,
        use_orcid_id: bool,
    ) -> PyResult<Self> {
        let text_module = py.import("s2and.text")?;
        let stop_words = extract_required_string_set(&text_module.getattr("STOPWORDS")?)?;
        let venue_stop_words =
            extract_required_string_set(&text_module.getattr("VENUE_STOP_WORDS")?)?;
        let name_prefixes = extract_required_string_set(&text_module.getattr("NAME_PREFIXES")?)?;
        let affiliation_stopwords = extract_affiliation_stopwords(py)?;
        let parallel_free = match &rows {
            RawFeaturizerRows::Arrow { papers, .. } => papers.len(),
            RawFeaturizerRows::Planner { papers, .. } => papers.len(),
        } >= PARALLEL_FREE_MIN_PAPERS;
        // Staging, language detection and assembly share the request's pool.
        let (signatures, papers, name_grams) = py.allow_threads(|| {
            install_with_optional_rayon_pool(num_threads, || -> PyResult<_> {
                let (unidecode_char_map, signature_inputs, paper_inputs, specter) = match &mut rows {
                    RawFeaturizerRows::Arrow {
                        signatures,
                        papers,
                        authors_by_paper,
                        specter_by_paper,
                        needed_paper_ids,
                    } => {
                        let unidecode_char_map =
                            unidecode_map_for_raw_arrow_inputs(signatures, papers, authors_by_paper);
                        let needed_paper_ids: Vec<&String> = needed_paper_ids.iter().collect();
                        let paper_authors: Vec<_> = needed_paper_ids
                            .iter()
                            .map(|id| authors_by_paper.remove(*id).unwrap_or_default())
                            .collect();
                        let (signature_inputs, paper_inputs) = rayon::join(
                            || {
                                signature_ids
                                    .par_iter()
                                    .map(|id| {
                                        let signature = signatures.get(id).ok_or_else(|| {
                                            pyo3::exceptions::PyKeyError::new_err(format!(
                                                "Arrow signatures input is missing signature_id '{id}'"
                                            ))
                                        })?;
                                        stage_raw_signature(id, signature, use_orcid_id)
                                    })
                                    .collect::<PyResult<Vec<_>>>()
                            },
                            || {
                                needed_paper_ids
                                    .par_iter()
                                    .zip(paper_authors.into_par_iter())
                                    .map(|(&id, authors)| {
                                        let paper = papers.get(id).ok_or_else(|| {
                                            pyo3::exceptions::PyValueError::new_err(format!(
                                                "Arrow signatures reference missing paper_id '{id}'"
                                            ))
                                        })?;
                                        stage_raw_paper(id, paper, authors)
                                    })
                                    .collect::<PyResult<Vec<_>>>()
                            },
                        );
                        (
                            std::borrow::Cow::Owned(unidecode_char_map),
                            signature_inputs?,
                            paper_inputs?,
                            needed_paper_ids
                                .iter()
                                .map(|id| specter_by_paper.get(*id))
                                .collect::<Vec<_>>(),
                        )
                    }
                    RawFeaturizerRows::Planner { signatures, papers, unidecode_char_map } => {
                        let (signature_inputs, paper_inputs) = rayon::join(
                            || {
                                signature_ids
                                    .par_iter()
                                    .zip(signatures.par_iter())
                                    .map(|(id, signature)| stage_raw_signature(id, signature, use_orcid_id))
                                    .collect::<PyResult<Vec<_>>>()
                            },
                            || {
                                papers
                                    .par_iter()
                                    .map(|row| stage_raw_paper(row.id, row.paper, row.authors.cloned().unwrap_or_default()))
                                    .collect::<PyResult<Vec<_>>>()
                            },
                        );
                        // Missing characters in prefetched rows use the same built-in table.
                        (
                            std::borrow::Cow::Borrowed(*unidecode_char_map),
                            signature_inputs?,
                            paper_inputs?,
                            papers.iter().map(|row| row.specter).collect(),
                        )
                    }
                };
                let computed_papers = preprocess_stage_papers(
                    &paper_inputs,
                    preprocess,
                    &unidecode_char_map,
                    &stop_words,
                    &venue_stop_words,
                );
                // Hundreds of thousands of rows hold many small allocations;
                // freeing them on the pool keeps the build from waiting on one thread.
                drop_rows(paper_inputs, parallel_free);
                // Paper order does not change the tables: this used to iterate a
                // HashMap, whose order differs between runs.
                let coauthor_tables = CoauthorTables::build(
                    computed_papers
                        .iter()
                        .map(|(paper_id, paper)| (paper_id, paper.authors.as_slice())),
                    preprocess,
                )?;
                let computed_signatures = preprocess_stage_signatures(
                    &signature_inputs,
                    &coauthor_tables,
                    &raw_name_counts,
                    &name_prefixes,
                    &affiliation_stopwords,
                    &unidecode_char_map,
                    preprocess,
                );
                drop_rows(signature_inputs, parallel_free);
                let (paper_coauthors, name_grams) = coauthor_tables.into_paper_list();
                assert_eq!(
                    computed_papers.len(),
                    paper_coauthors.len(),
                    "every preprocessed paper has coauthor aggregates"
                );
                // Fill the signature map before assembling papers: building both at
                // once held both sets of transient rows and raised the build's peak.
                let mut signatures: HashMap<String, SignatureData> =
                    HashMap::with_capacity_and_hasher(computed_signatures.len(), Default::default());
                signatures.extend(computed_signatures);
                // Dense ids keep each field's hash order and equality, so pair
                // features keep their bits; the id tables drop after this build.
                let field_ids = |field: fn(&StagePaperPreprocessed) -> &Option<CounterData>| {
                    DenseIds::build(
                        computed_papers
                            .par_iter()
                            .filter_map(move |(_, paper)| field(paper).as_ref()),
                    )
                    .map_err(pyo3::exceptions::PyValueError::new_err)
                };
                let venue_ids = field_ids(|paper| &paper.venue_ngrams)?;
                let title_word_ids = field_ids(|paper| &paper.title_words)?;
                let title_char_ids = field_ids(|paper| &paper.title_chars)?;
                let journal_ids = field_ids(|paper| &paper.journal_ngrams)?;
                // Coauthor aggregates come in `computed_papers` order, and SPECTER
                // rows are shared buffers, so nothing is removed from a map.
                let paper_rows: Vec<(PaperId, PaperData)> = computed_papers
                    .into_par_iter()
                    .zip(paper_coauthors.into_par_iter())
                    .zip(specter.into_par_iter())
                    .map(|(((paper_id, paper), coauthors), specter)| {
                        let specter = specter.cloned();
                        let specter_norm = specter.as_ref().map(|values| vector_norm_f32(values));
                        (
                            paper_id,
                            PaperData {
                                venue_ngrams: paper.venue_ngrams.map(|counter| venue_ids.dense(counter)),
                                title_words: paper.title_words.map(|counter| title_word_ids.dense(counter)),
                                title_chars: paper.title_chars.map(|counter| title_char_ids.dense(counter)),
                                year: paper.year,
                                has_abstract: paper.has_abstract,
                                predicted_language: paper.predicted_language,
                                language_reliability: paper.language_reliability,
                                journal_ngrams: paper.journal_ngrams.map(|counter| journal_ids.dense(counter)),
                                coauthors,
                                specter,
                                specter_norm,
                            },
                        )
                    })
                    .collect();
                let mut papers: HashMap<PaperId, PaperData> =
                    HashMap::with_capacity_and_hasher(paper_rows.len(), Default::default());
                papers.extend(paper_rows);
                Ok((signatures, papers, name_grams))
            })
        })?;
        if let RawFeaturizerRows::Arrow {
            signatures,
            papers,
            specter_by_paper,
            ..
        } = rows
        {
            if parallel_free {
                // Return the pages held by the workers before allocating scoring buffers.
                py.allow_threads(|| {
                    install_with_optional_rayon_pool(num_threads, || {
                        rayon::join(
                            || signatures.into_par_iter().for_each(drop),
                            || {
                                rayon::join(
                                    || papers.into_par_iter().for_each(drop),
                                    || specter_by_paper.into_par_iter().for_each(drop),
                                )
                            },
                        );
                    });
                    crate::rayon_pool::collect_freed_memory_on_pool_workers();
                });
            }
        }
        let name_tuples = extract_name_tuples_argument(name_tuples)?;

        Ok(RustFeaturizer {
            signatures: Arc::new(signatures),
            signature_ids: Arc::new(signature_ids),
            papers: Arc::new(papers),
            name_grams: Arc::new(name_grams),
            name_tuples: Arc::new(name_tuples),
            cluster_seeds_disallow,
            cluster_seeds_require,
            cluster_seed_require_value,
            cluster_seed_disallow_value,
            legacy_paper_years: false,
            name_counts_manifest_sha256: raw_name_counts.manifest_sha256().map(str::to_owned),
            cluster_seeds_disallow_index: OnceLock::new(),
        })
    }
}

#[pymethods]
impl RustFeaturizer {
    /// Keep source stamps on requests scored by contract 1.
    fn with_legacy_paper_years(&self) -> Self {
        Self {
            legacy_paper_years: true,
            ..self.clone()
        }
    }

    #[staticmethod]
    #[pyo3(
        signature = (
            dataset,
            signature_ids,
            name_tuples,
            *,
            cluster_seeds_path = None,
            cluster_seed_disallows_path = None,
            preprocess = true,
            cluster_seed_require_value = 0.0,
            cluster_seed_disallow_value = 10000.0,
            num_threads = None,
            use_orcid_id = true
        )
    )]
    fn from_arrow_dataset(
        py: Python<'_>,
        dataset: PyRef<'_, ArrowDataset>,
        signature_ids: Option<&Bound<'_, PyAny>>,
        name_tuples: Option<&Bound<'_, PyAny>>,
        cluster_seeds_path: Option<String>,
        cluster_seed_disallows_path: Option<String>,
        preprocess: bool,
        cluster_seed_require_value: f64,
        cluster_seed_disallow_value: f64,
        num_threads: Option<usize>,
        use_orcid_id: bool,
    ) -> PyResult<Self> {
        let dataset = dataset.shared();
        let requested_signature_ids = match signature_ids {
            Some(obj) if !obj.is_none() => Some(
                PyIterator::from_object(obj)?
                    .map(|item| item.and_then(|value| value.extract::<String>()))
                    .collect::<PyResult<Vec<_>>>()?,
            ),
            _ => None,
        };
        let keep_signature_ids: Option<HashSet<String>> = requested_signature_ids
            .as_ref()
            .map(|ids| ids.iter().cloned().collect());

        let (raw_signatures, _) =
            py.allow_threads(|| dataset.read_signatures(keep_signature_ids.as_ref(), num_threads))?;
        let mut signature_ids = match requested_signature_ids {
            Some(ids) => ids,
            None => {
                let mut ids = raw_signatures.keys().cloned().collect::<Vec<_>>();
                ids.sort_unstable();
                ids
            }
        };
        let mut seen_signature_ids =
            HashSet::<String>::with_capacity_and_hasher(signature_ids.len(), Default::default());
        signature_ids.retain(|signature_id| seen_signature_ids.insert(signature_id.clone()));
        let missing_signature_ids = signature_ids
            .iter()
            .filter(|signature_id| !raw_signatures.contains_key(*signature_id))
            .take(10)
            .cloned()
            .collect::<Vec<_>>();
        if !missing_signature_ids.is_empty() {
            return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                "Arrow signatures input is missing requested signature ids: {missing_signature_ids:?}"
            )));
        }
        let selected_signature_id_set = signature_ids.iter().cloned().collect::<HashSet<_>>();
        let needed_paper_ids = signature_ids
            .iter()
            .filter_map(|signature_id| raw_signatures.get(signature_id))
            .map(|signature| signature.paper_id.clone())
            .collect::<HashSet<_>>();
        // The three tables read concurrently; errors keep their serial precedence.
        let (papers_result, (authors_result, specter_result)) = py.allow_threads(|| {
            install_with_optional_rayon_pool(num_threads, || {
                rayon::join(
                    || dataset.read_papers(&needed_paper_ids, num_threads),
                    || {
                        rayon::join(
                            || dataset.read_paper_authors(&needed_paper_ids, num_threads),
                            || {
                                if dataset.has_specter() {
                                    dataset
                                        .read_specter(&needed_paper_ids, num_threads)
                                        .map(|(specter, _)| specter)
                                } else {
                                    Ok(HashMap::default())
                                }
                            },
                        )
                    },
                )
            })
        });
        let (raw_papers, _) = papers_result?;
        let (raw_authors_by_paper, _) = authors_result?;
        let specter_by_paper = specter_result?;
        let (cluster_seeds_require, cluster_seeds_disallow) = Self::read_seed_constraints(
            cluster_seeds_path.as_deref(),
            cluster_seed_disallows_path.as_deref(),
            &selected_signature_id_set,
            num_threads,
        )?;
        Self::from_raw_rows(
            py,
            RawFeaturizerRows::Arrow {
                signatures: raw_signatures,
                papers: raw_papers,
                authors_by_paper: raw_authors_by_paper,
                specter_by_paper,
                needed_paper_ids,
            },
            signature_ids,
            cluster_seeds_require,
            cluster_seeds_disallow,
            dataset.name_counts(),
            name_tuples,
            preprocess,
            cluster_seed_require_value,
            cluster_seed_disallow_value,
            num_threads,
            use_orcid_id,
        )
    }

    #[getter]
    fn name_counts_manifest_sha256(&self) -> Option<&str> {
        self.name_counts_manifest_sha256.as_deref()
    }

    /// View over some of this featurizer's signatures, in the given order, with seed
    /// constraints read from request sidecars exactly as `from_arrow_dataset` reads them.
    ///
    /// Signature and paper preprocessing does not depend on which other signatures are
    /// loaded, so the view featurizes like a fresh build over `signature_ids`. Subblocked
    /// attachment passes use it instead of rebuilding the block's featurizer every pass.
    #[pyo3(signature = (signature_ids, cluster_seeds_path=None, cluster_seed_disallows_path=None, num_threads=None))]
    fn view_with_cluster_seed_sidecars(
        &self,
        py: Python<'_>,
        signature_ids: Vec<String>,
        cluster_seeds_path: Option<String>,
        cluster_seed_disallows_path: Option<String>,
        num_threads: Option<usize>,
    ) -> PyResult<Self> {
        let mut selected_signature_id_set =
            HashSet::<String>::with_capacity_and_hasher(signature_ids.len(), Default::default());
        let mut ordered_signature_ids = signature_ids;
        ordered_signature_ids
            .retain(|signature_id| selected_signature_id_set.insert(signature_id.clone()));
        let missing_signature_ids = ordered_signature_ids
            .iter()
            .filter(|signature_id| !self.signatures.contains_key(*signature_id))
            .take(10)
            .cloned()
            .collect::<Vec<_>>();
        if !missing_signature_ids.is_empty() {
            return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                "featurizer view is missing requested signature ids: {missing_signature_ids:?}"
            )));
        }
        // The same selection as a fresh build: an attachment pass's sidecar lists
        // every seed of the block, so it runs on the request's pool.
        let (cluster_seeds_require, cluster_seeds_disallow) = py.allow_threads(|| {
            Self::read_seed_constraints(
                cluster_seeds_path.as_deref(),
                cluster_seed_disallows_path.as_deref(),
                &selected_signature_id_set,
                num_threads,
            )
        })?;
        Ok(Self {
            signatures: Arc::clone(&self.signatures),
            signature_ids: Arc::new(ordered_signature_ids),
            papers: Arc::clone(&self.papers),
            name_grams: Arc::clone(&self.name_grams),
            name_tuples: Arc::clone(&self.name_tuples),
            cluster_seeds_disallow,
            cluster_seeds_require,
            cluster_seed_require_value: self.cluster_seed_require_value,
            cluster_seed_disallow_value: self.cluster_seed_disallow_value,
            legacy_paper_years: self.legacy_paper_years,
            name_counts_manifest_sha256: self.name_counts_manifest_sha256.clone(),
            cluster_seeds_disallow_index: OnceLock::new(),
        })
    }

    /// Create a request-owned seed overlay sharing the prepared feature backing.
    fn with_cluster_seeds(
        &self,
        cluster_seeds_require: &Bound<'_, PyAny>,
        cluster_seeds_disallow: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            signatures: Arc::clone(&self.signatures),
            signature_ids: Arc::clone(&self.signature_ids),
            papers: Arc::clone(&self.papers),
            name_grams: Arc::clone(&self.name_grams),
            name_tuples: Arc::clone(&self.name_tuples),
            cluster_seeds_require: extract_cluster_seeds_require(cluster_seeds_require)?,
            cluster_seeds_disallow: extract_pair_set(cluster_seeds_disallow)?,
            cluster_seed_require_value: self.cluster_seed_require_value,
            cluster_seed_disallow_value: self.cluster_seed_disallow_value,
            legacy_paper_years: self.legacy_paper_years,
            name_counts_manifest_sha256: self.name_counts_manifest_sha256.clone(),
            cluster_seeds_disallow_index: OnceLock::new(),
        })
    }

    #[pyo3(
        signature = (
            pairs,
            low_value = 0.0,
            high_value = 10000.0,
            dont_merge_cluster_seeds = true,
            incremental_dont_use_cluster_seeds = false,
            num_threads = None,
            suppress_orcid = false
        )
    )]
    fn get_constraints_matrix_indexed(
        &self,
        py: Python<'_>,
        pairs: Vec<(u32, u32)>,
        low_value: f64,
        high_value: f64,
        dont_merge_cluster_seeds: bool,
        incremental_dont_use_cluster_seeds: bool,
        num_threads: Option<usize>,
        suppress_orcid: bool,
    ) -> PyResult<Vec<Option<f64>>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }

        let signature_ids = self.signature_id_order();
        let signature_count = signature_ids.len();
        for (left_idx, right_idx) in pairs.iter() {
            let left = *left_idx as usize;
            let right = *right_idx as usize;
            if left >= signature_count || right >= signature_count {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "pair index out of range: left={} right={} signature_count={}",
                    left, right, signature_count
                )));
            }
        }

        let values = py.allow_threads(|| {
            let compute = || -> PyResult<Vec<Option<f64>>> {
                let (keys, slots) =
                    self.constraint_keys_for_pairs(signature_ids, pairs.iter().copied())?;
                Ok(pairs
                    .par_iter()
                    .map(|(left_idx, right_idx)| {
                        self.constraint_value_from_keys(
                            &keys,
                            slots[*left_idx as usize] as usize,
                            slots[*right_idx as usize] as usize,
                            low_value,
                            high_value,
                            dont_merge_cluster_seeds,
                            incremental_dont_use_cluster_seeds,
                            suppress_orcid,
                        )
                    })
                    .collect::<Vec<_>>())
            };
            install_with_optional_rayon_pool(num_threads, compute)
        })?;

        Ok(values)
    }

    #[pyo3(
        signature = (
            left_signature_indices,
            right_signature_indices,
            low_value = 0.0,
            high_value = 10000.0,
            dont_merge_cluster_seeds = true,
            incremental_dont_use_cluster_seeds = false,
            num_threads = None,
            suppress_orcid = false,
            large_integer = 100000.0
        )
    )]
    fn linker_pair_index_arrays_constraint_labels<'py>(
        &self,
        py: Python<'py>,
        left_signature_indices: PyReadonlyArray1<'py, u32>,
        right_signature_indices: PyReadonlyArray1<'py, u32>,
        low_value: f64,
        high_value: f64,
        dont_merge_cluster_seeds: bool,
        incremental_dont_use_cluster_seeds: bool,
        num_threads: Option<usize>,
        suppress_orcid: bool,
        large_integer: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let left_indices = left_signature_indices.as_slice()?;
        let right_indices = right_signature_indices.as_slice()?;
        let pair_count = left_indices.len();
        if right_indices.len() != pair_count {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "left_signature_indices and right_signature_indices must have equal length: left={} right={}",
                left_indices.len(),
                right_indices.len()
            )));
        }

        let signature_ids = self.signature_id_order();
        for (left_idx, right_idx) in left_indices.iter().zip(right_indices.iter()) {
            let left = *left_idx as usize;
            let right = *right_idx as usize;
            if left >= signature_ids.len() || right >= signature_ids.len() {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "pair index out of range: left={} right={} signature_count={}",
                    left,
                    right,
                    signature_ids.len()
                )));
            }
        }

        let labels = py.allow_threads(|| {
            let compute = || -> PyResult<Vec<f64>> {
                let (keys, slots) = self.constraint_keys_for_pairs(
                    signature_ids,
                    left_indices
                        .iter()
                        .copied()
                        .zip(right_indices.iter().copied()),
                )?;
                Ok(left_indices
                    .par_iter()
                    .zip(right_indices.par_iter())
                    .map(|(left_idx, right_idx)| {
                        match self.constraint_value_from_keys(
                            &keys,
                            slots[*left_idx as usize] as usize,
                            slots[*right_idx as usize] as usize,
                            low_value,
                            high_value,
                            dont_merge_cluster_seeds,
                            incremental_dont_use_cluster_seeds,
                            suppress_orcid,
                        ) {
                            Some(value) => value - large_integer,
                            None => f64::NAN,
                        }
                    })
                    .collect::<Vec<f64>>())
            };
            install_with_optional_rayon_pool(num_threads, compute)
        })?;
        Ok(numpy::ndarray::Array1::from_vec(labels).into_pyarray(py))
    }

    #[pyo3(
        signature = (
            row_indices,
            row_count,
            pair_distances,
            pair_labels = None,
            num_threads = None,
            large_integer = 100000.0,
            hard_disallow_distance = 10000.0
        )
    )]
    fn linker_pair_distance_accumulators<'py>(
        &self,
        py: Python<'py>,
        row_indices: PyReadonlyArray1<'py, u32>,
        row_count: usize,
        pair_distances: PyReadonlyArray1<'py, f64>,
        pair_labels: Option<PyReadonlyArray1<'py, f64>>,
        num_threads: Option<usize>,
        large_integer: f64,
        hard_disallow_distance: f64,
    ) -> PyResult<(
        Bound<'py, PyArray1<u32>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray2<f64>>,
        u64,
    )> {
        let owner_row_indices = row_indices.as_slice()?;
        let model_distances = pair_distances.as_slice()?;
        let pair_count = owner_row_indices.len();
        if model_distances.len() != pair_count {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "row_indices and pair_distances must have equal length: rows={} distances={}",
                owner_row_indices.len(),
                model_distances.len()
            )));
        }
        let labels = match pair_labels.as_ref() {
            Some(values) => {
                let slice = values.as_slice()?;
                if slice.len() != pair_count {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "pair_labels length must match row_indices length: labels={} rows={}",
                        slice.len(),
                        pair_count
                    )));
                }
                Some(slice)
            }
            None => None,
        };
        for row_index in owner_row_indices.iter() {
            let bounded = *row_index as usize;
            if bounded >= row_count {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "row index out of range: row_index={} row_count={}",
                    bounded, row_count
                )));
            }
        }

        let accumulate_range =
            |start: usize, end: usize| -> Result<LinkerPairDistanceAccumulator, String> {
                let mut accumulator = LinkerPairDistanceAccumulator::new(row_count);
                for pair_offset in start..end {
                    let label = labels.map(|values| values[pair_offset]).unwrap_or(f64::NAN);
                    let value = if label.is_nan() {
                        model_distances[pair_offset]
                    } else {
                        label + large_integer
                    };
                    if value.is_nan() {
                        return Err("pairwise model returned NaN distance".to_string());
                    }
                    let row = owner_row_indices[pair_offset] as usize;
                    accumulator.counts[row] = accumulator.counts[row].saturating_add(1);
                    accumulator.sums[row] += value;
                    if value < accumulator.mins[row] {
                        accumulator.mins[row] = value;
                    }
                    if value >= hard_disallow_distance {
                        accumulator.hard_disallow_pair_count =
                            accumulator.hard_disallow_pair_count.saturating_add(1);
                    }
                    let top_start = row * 5;
                    Self::update_top5_distance(
                        &mut accumulator.top_distances[top_start..top_start + 5],
                        value,
                    );
                }
                Ok(accumulator)
            };

        let accumulator = if num_threads.is_some_and(|threads| threads > 1) && pair_count > 1 {
            py.allow_threads(|| {
                let compute = || {
                    let requested_threads = num_threads.unwrap_or(1).max(1);
                    let shard_count = requested_threads.min(pair_count);
                    let chunk_size = pair_count.div_ceil(shard_count);
                    let partials = (0..pair_count)
                        .step_by(chunk_size)
                        .collect::<Vec<_>>()
                        .into_par_iter()
                        .map(|start| accumulate_range(start, (start + chunk_size).min(pair_count)))
                        .collect::<Result<Vec<_>, _>>()?;
                    let mut merged = LinkerPairDistanceAccumulator::new(row_count);
                    for partial in partials {
                        merged.merge_from(partial);
                    }
                    Ok::<LinkerPairDistanceAccumulator, String>(merged)
                };
                install_with_optional_rayon_pool(num_threads, compute)
            })
            .map_err(pyo3::exceptions::PyValueError::new_err)?
        } else {
            accumulate_range(0, pair_count).map_err(pyo3::exceptions::PyValueError::new_err)?
        };

        let top_array =
            numpy::ndarray::Array2::from_shape_vec((row_count, 5), accumulator.top_distances)
                .map_err(|err| {
                    pyo3::exceptions::PyRuntimeError::new_err(format!(
                        "Failed to build top-distance matrix: {}",
                        err
                    ))
                })?;
        Ok((
            numpy::ndarray::Array1::from_vec(accumulator.counts).into_pyarray(py),
            numpy::ndarray::Array1::from_vec(accumulator.sums).into_pyarray(py),
            numpy::ndarray::Array1::from_vec(accumulator.mins).into_pyarray(py),
            top_array.into_pyarray(py),
            accumulator.hard_disallow_pair_count,
        ))
    }

    #[pyo3(
        signature = (
            block_signature_indices,
            start_offset = 0,
            max_pairs = None,
            low_value = 0.0,
            high_value = 10000.0,
            dont_merge_cluster_seeds = true,
            incremental_dont_use_cluster_seeds = false,
            num_threads = None,
            suppress_orcid = false,
            orcid_name_waiver = None
        )
    )]
    fn get_constraints_block_upper_triangle_indexed(
        &self,
        py: Python<'_>,
        block_signature_indices: Vec<u32>,
        start_offset: usize,
        max_pairs: Option<usize>,
        low_value: f64,
        high_value: f64,
        dont_merge_cluster_seeds: bool,
        incremental_dont_use_cluster_seeds: bool,
        num_threads: Option<usize>,
        suppress_orcid: bool,
        orcid_name_waiver: Option<(usize, f64)>,
    ) -> PyResult<(Vec<u32>, Vec<u32>, Vec<Option<f64>>)> {
        self.constraints_block_upper_triangle_indexed_impl(
            py,
            block_signature_indices,
            start_offset,
            max_pairs,
            low_value,
            high_value,
            dont_merge_cluster_seeds,
            incremental_dont_use_cluster_seeds,
            num_threads,
            suppress_orcid,
            true,
            orcid_name_waiver,
        )
    }

    /// Return `value - large_integer` per pair, or NaN when no constraint applies.
    ///
    /// Bulk prediction uses these as model labels. One array avoids a Python float per pair.
    #[pyo3(
        signature = (
            block_signature_indices,
            large_integer,
            start_offset = 0,
            max_pairs = None,
            low_value = 0.0,
            high_value = 10000.0,
            dont_merge_cluster_seeds = true,
            incremental_dont_use_cluster_seeds = false,
            num_threads = None,
            suppress_orcid = false,
            orcid_name_waiver = None
        )
    )]
    fn _constraint_labels_block_upper_triangle_indexed<'py>(
        &self,
        py: Python<'py>,
        block_signature_indices: Vec<u32>,
        large_integer: f64,
        start_offset: usize,
        max_pairs: Option<usize>,
        low_value: f64,
        high_value: f64,
        dont_merge_cluster_seeds: bool,
        incremental_dont_use_cluster_seeds: bool,
        num_threads: Option<usize>,
        suppress_orcid: bool,
        orcid_name_waiver: Option<(usize, f64)>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (_, _, values) = self.constraints_block_upper_triangle_indexed_impl(
            py,
            block_signature_indices,
            start_offset,
            max_pairs,
            low_value,
            high_value,
            dont_merge_cluster_seeds,
            incremental_dont_use_cluster_seeds,
            num_threads,
            suppress_orcid,
            false,
            orcid_name_waiver,
        )?;
        let labels: Vec<f64> = values
            .into_iter()
            .map(|value| match value {
                Some(value) => value - large_integer,
                None => f64::NAN,
            })
            .collect();
        Ok(numpy::ndarray::Array1::from_vec(labels).into_pyarray(py))
    }

    /// Free paper buffers before dropping remaining metadata in the background.
    ///
    /// Views and other handles keep their shares; the data is freed with the
    /// last one. This handle has no signatures afterwards. With `num_threads`
    /// the papers are freed on a pool of that size.
    #[pyo3(signature = (num_threads = None))]
    fn release(&mut self, py: Python<'_>, num_threads: Option<usize>) {
        // Free paper buffers before residual scoring allocates its feature matrix.
        let papers = std::mem::replace(&mut self.papers, Arc::new(HashMap::default()));
        match (Arc::try_unwrap(papers), num_threads) {
            // Freeing hundreds of thousands of papers on one thread took most of a second.
            (Ok(papers), Some(_)) if papers.len() >= PARALLEL_FREE_MIN_PAPERS => {
                py.allow_threads(|| {
                    install_with_optional_rayon_pool(num_threads, || {
                        papers.into_par_iter().for_each(drop)
                    })
                })
            }
            (papers, _) => drop(papers),
        }
        let dropped = (
            std::mem::replace(&mut self.signatures, Arc::new(HashMap::default())),
            std::mem::replace(&mut self.signature_ids, Arc::new(Vec::new())),
            std::mem::replace(&mut self.name_grams, Arc::new(NameGrams::default())),
            std::mem::replace(&mut self.name_tuples, Arc::new(HashMap::default())),
            std::mem::take(&mut self.cluster_seeds_disallow),
            std::mem::take(&mut self.cluster_seeds_require),
            self.cluster_seeds_disallow_index.take(),
        );
        std::thread::spawn(move || {
            drop(dropped);
            crate::rayon_pool::collect_freed_memory_on_pool_workers();
        });
    }

    fn signature_ids(&self) -> Vec<String> {
        self.signature_id_order().to_vec()
    }

    /// Whether this featurizer holds exactly `signature_ids`, in that order.
    ///
    /// A caller that built it over ids it holds reuses them instead of copying
    /// every id out through `signature_ids`, a new Python string per id.
    fn has_signature_order(
        &self,
        signature_ids: &Bound<'_, pyo3::types::PyTuple>,
    ) -> PyResult<bool> {
        let order = self.signature_id_order();
        if signature_ids.len() != order.len() {
            return Ok(false);
        }
        for (item, expected) in signature_ids.iter().zip(order) {
            let Ok(text) = item.downcast::<pyo3::types::PyString>() else {
                return Ok(false);
            };
            if text.to_str()? != expected.as_str() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn signature_name_counts_present(&self) -> Vec<(String, bool)> {
        self.signature_id_order()
            .iter()
            .filter_map(|signature_id| {
                self.signatures
                    .get(signature_id)
                    .map(|signature| (signature_id.clone(), signature.name_counts.is_some()))
            })
            .collect()
    }

    /// First-name and ORCID facts for name-conflict repair.
    ///
    /// Returns the ids of signatures whose normalized first name holds a word longer
    /// than one character, and `(signature_id, orcid)` for signatures with an ORCID.
    /// "j p", from "J.-P.", is two initials and not a full first name.
    fn name_conflict_facts(&self) -> (Vec<String>, Vec<(String, String)>) {
        let mut full_first_names = Vec::new();
        let mut orcids = Vec::new();
        for signature_id in self.signature_id_order() {
            let Some(signature) = self.signatures.get(signature_id) else {
                continue;
            };
            if has_full_first_name(signature) {
                full_first_names.push(signature_id.clone());
            }
            if let Some(orcid) = &signature.orcid {
                orcids.push((signature_id.clone(), orcid.clone()));
            }
        }
        (full_first_names, orcids)
    }

    /// Source year per signature for the year-gap split, including stamps on undated papers.
    fn signature_years(&self) -> Vec<(String, i64)> {
        self.signature_id_order()
            .iter()
            .filter_map(|signature_id| {
                let signature = self.signatures.get(signature_id)?;
                let year = self.papers.get(&signature.paper_id)?.year?;
                (year > 0).then(|| (signature_id.clone(), year))
            })
            .collect()
    }

    /// First word of the normalized first name per signature, for words of two or more
    /// characters, with the signature's last-name-and-first-initial name count when loaded.
    /// The year-gap split keeps two parts of a small block's cluster together when they
    /// share one; a large count marks a common surname.
    fn signature_first_names(&self) -> Vec<(String, String, Option<f64>)> {
        self.signature_id_order()
            .iter()
            .filter_map(|signature_id| {
                let signature = self.signatures.get(signature_id)?;
                let word = signature.first_normalized()?.split_whitespace().next()?;
                let count = signature
                    .name_counts
                    .as_ref()
                    .map(|counts| counts.last_first_initial);
                word.chars()
                    .nth(1)
                    .is_some()
                    .then(|| (signature_id.clone(), word.to_string(), count))
            })
            .collect()
    }

    /// Facts for the repair's reading step: `(signature_id, reading)` for signatures whose
    /// given name has a joined-initials reading (tag J or W), and `(signature_id, reading)`
    /// for signatures without one whose name spells a reading that some signature has
    /// (`constraints::spelled_reading_forms`).
    fn joined_reading_facts(&self) -> (Vec<(String, String)>, Vec<(String, String)>) {
        let mut readings = Vec::new();
        let mut values: HashSet<&str> = HashSet::default();
        for signature_id in self.signature_id_order() {
            let Some(signature) = self.signatures.get(signature_id) else {
                continue;
            };
            let value = signature.cjk_given_name.as_deref();
            if crate::constraints::is_joined_reading(value) {
                let value = value.unwrap_or("");
                values.insert(value);
                readings.push((signature_id.clone(), value.to_string()));
            }
        }
        let mut spellers = Vec::new();
        if values.is_empty() {
            return (readings, spellers);
        }
        for signature_id in self.signature_id_order() {
            let Some(signature) = self.signatures.get(signature_id) else {
                continue;
            };
            let value = signature.cjk_given_name.as_deref();
            if crate::constraints::is_joined_reading(value) {
                continue;
            }
            let first = signature.first_normalized().unwrap_or("");
            let middle = signature.middle.as_deref().unwrap_or("");
            for form in crate::constraints::spelled_reading_forms(
                first.split_whitespace().chain(middle.split_whitespace()),
                value,
            ) {
                if values.contains(form.as_str()) {
                    spellers.push((signature_id.clone(), form));
                }
            }
        }
        (readings, spellers)
    }

    fn cluster_seeds_require(&self) -> Vec<(String, String)> {
        let mut pairs: Vec<(String, String)> = self
            .cluster_seeds_require
            .iter()
            .map(|(signature_id, cluster_id)| {
                (signature_id.clone(), cluster_id_to_string(cluster_id))
            })
            .collect();
        pairs.sort_by(|left, right| left.0.cmp(&right.0));
        pairs
    }

    #[pyo3(signature = (pairs, selected_indices = None, num_threads = None, nan_value = f64::NAN))]
    fn featurize_pairs_matrix_indexed<'py>(
        &self,
        py: Python<'py>,
        mut pairs: Vec<(u32, u32)>,
        selected_indices: Option<Vec<usize>>,
        num_threads: Option<usize>,
        nan_value: f64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let row_count = pairs.len();
        let full_cols = self.full_feature_count();
        let indices = resolve_feature_indices("selected_indices", selected_indices, full_cols)?;
        let out_cols = indices.len();
        if row_count == 0 {
            let empty = numpy::ndarray::Array2::<f64>::zeros((0, out_cols));
            return Ok(empty.into_pyarray(py));
        }

        let lookup = py.allow_threads(|| {
            install_with_optional_rayon_pool(num_threads, || {
                self.adaptive_signature_paper_lookup_for_pair_tuples(&mut pairs)
            })
        })?;

        if out_cols == 0 {
            let empty_cols = numpy::ndarray::Array2::<f64>::zeros((row_count, 0));
            return Ok(empty_cols.into_pyarray(py));
        }

        let out = py.allow_threads(|| {
            let compute = || match &lookup {
                OwnedSignaturePaperLookup::Dense(dense_lookup) => {
                    self.featurize_pair_index_matrix(&pairs, &indices, nan_value, &|index| {
                        dense_lookup[index as usize]
                            .expect("dense signature index was validated before featurization")
                    })
                }
                OwnedSignaturePaperLookup::Compact(compact_lookup) => self
                    .featurize_pair_index_matrix(&pairs, &indices, nan_value, &|index| {
                        compact_lookup[index as usize]
                    }),
            };
            install_with_optional_rayon_pool(num_threads, compute)
        });

        let array =
            numpy::ndarray::Array2::from_shape_vec((row_count, out_cols), out).map_err(|err| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "Failed to build output matrix: {}",
                    err
                ))
            })?;
        Ok(array.into_pyarray(py))
    }

    /// Features of chosen rows of one chunk of a block's upper triangle.
    ///
    /// Equals `featurize_pairs_matrix_indexed` over the pairs of those rows, in
    /// the order given, without building the pairs as Python tuples. `scored_rows`
    /// are offsets into the chunk `[start_offset, start_offset + max_pairs)`.
    #[pyo3(signature = (
        block_signature_indices,
        start_offset,
        max_pairs,
        scored_rows,
        selected_indices = None,
        num_threads = None,
        nan_value = f64::NAN
    ))]
    #[allow(clippy::too_many_arguments)]
    fn featurize_block_upper_triangle_rows_indexed<'py>(
        &self,
        py: Python<'py>,
        block_signature_indices: Vec<u32>,
        start_offset: usize,
        max_pairs: Option<usize>,
        scored_rows: PyReadonlyArray1<'py, i64>,
        selected_indices: Option<Vec<usize>>,
        num_threads: Option<usize>,
        nan_value: f64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let block_size = block_signature_indices.len();
        let chunk_pair_count = upper_triangle_range_len(block_size, start_offset, max_pairs)?;
        // Each scored row's pair comes from its offset; listing the whole chunk
        // only to pick a few rows cost a pass over millions of pairs.
        let pairs = scored_rows
            .as_slice()?
            .iter()
            .map(|&row| {
                usize::try_from(row)
                    .ok()
                    .filter(|row| *row < chunk_pair_count)
                    .map(|row| {
                        let (left, right) = upper_triangle_pair_at(block_size, start_offset + row);
                        (
                            block_signature_indices[left],
                            block_signature_indices[right],
                        )
                    })
                    .ok_or_else(|| {
                        pyo3::exceptions::PyIndexError::new_err(format!(
                            "scored row {} is outside the chunk of {} pairs",
                            row, chunk_pair_count
                        ))
                    })
            })
            .collect::<PyResult<Vec<(u32, u32)>>>()?;
        self.featurize_pairs_matrix_indexed(py, pairs, selected_indices, num_threads, nan_value)
    }

    /// Class-0 probabilities of chosen rows of one chunk of a block's upper
    /// triangle, featurized and scored tile by tile on the pool.
    ///
    /// Equals featurizing the rows with `main_indices` and `nameless_indices`,
    /// scoring each matrix with its booster, and averaging the class-0
    /// probabilities as `((1 - p_main) + (1 - p_nameless)) / 2`, or taking
    /// `1 - p_main` without a nameless booster. No feature matrix is built,
    /// so the batch path's copies, column gathers and page faults are gone.
    /// `scored_rows` are offsets into the chunk; None scores every row.
    #[pyo3(signature = (
        block_signature_indices,
        start_offset,
        max_pairs,
        scored_rows,
        main_indices,
        main_booster,
        nameless_indices = None,
        nameless_booster = None,
        num_threads = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn score_block_upper_triangle_rows_indexed<'py>(
        &self,
        py: Python<'py>,
        block_signature_indices: Vec<u32>,
        start_offset: usize,
        max_pairs: Option<usize>,
        scored_rows: Option<PyReadonlyArray1<'py, i64>>,
        main_indices: Vec<usize>,
        main_booster: PyRef<'py, RustLightGBMBooster>,
        nameless_indices: Option<Vec<usize>>,
        nameless_booster: Option<PyRef<'py, RustLightGBMBooster>>,
        num_threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let tile = FUSED_SCORING_TILE;

        let signature_ids = self.signature_id_order();
        let signature_count = signature_ids.len();
        for signature_index in block_signature_indices.iter() {
            let global_idx = *signature_index as usize;
            if global_idx >= signature_count {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "block signature index out of range: index={} signature_count={}",
                    global_idx, signature_count
                )));
            }
        }
        let full_cols = self.full_feature_count();
        let main_indices = resolve_feature_indices("main_indices", Some(main_indices), full_cols)?;
        let nameless_indices = match nameless_indices {
            Some(indices) => Some(resolve_feature_indices(
                "nameless_indices",
                Some(indices),
                full_cols,
            )?),
            None => None,
        };
        if nameless_indices.is_some() != nameless_booster.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "nameless_indices and nameless_booster must be given together",
            ));
        }
        let main: &RustLightGBMBooster = &main_booster;
        let nameless: Option<&RustLightGBMBooster> = nameless_booster.as_deref();
        if main.feature_width() != main_indices.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "main booster expects {} features, got {} main_indices",
                main.feature_width(),
                main_indices.len()
            )));
        }
        let nameless_cols = nameless_indices.as_ref().map_or(0, Vec::len);
        if let Some(booster) = nameless {
            if booster.feature_width() != nameless_cols {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "nameless booster expects {} features, got {} nameless_indices",
                    booster.feature_width(),
                    nameless_cols
                )));
            }
        }

        let mut block_lookup: Vec<(&SignatureData, &PaperData)> =
            Vec::with_capacity(block_signature_indices.len());
        for signature_index in block_signature_indices.iter() {
            let global_idx = *signature_index as usize;
            let signature_id = &signature_ids[global_idx];
            let signature = self
                .signatures
                .get(signature_id)
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(signature_id.clone()))?;
            let paper = self.papers.get(&signature.paper_id).ok_or_else(|| {
                pyo3::exceptions::PyKeyError::new_err(signature.paper_id.to_string())
            })?;
            block_lookup.push((signature, paper));
        }
        let block_size = block_lookup.len();
        let chunk_pair_count = upper_triangle_range_len(block_size, start_offset, max_pairs)?;
        let scored_rows: Option<&[i64]> = match scored_rows.as_ref() {
            Some(rows) => Some(rows.as_slice()?),
            None => None,
        };
        if let Some(rows) = scored_rows {
            if let Some(row) = rows
                .iter()
                .find(|row| usize::try_from(**row).map_or(true, |row| row >= chunk_pair_count))
            {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "scored row {} is outside the chunk of {} pairs",
                    row, chunk_pair_count
                )));
            }
        }
        let row_count = scored_rows.map_or(chunk_pair_count, <[i64]>::len);
        let main_cols = main_indices.len();
        let mut out = vec![0.0f64; row_count];
        py.allow_threads(|| {
            install_with_optional_rayon_pool(num_threads, || {
                out.par_chunks_mut(tile).enumerate().for_each_init(
                    || {
                        (
                            vec![0.0f64; tile * main_cols],
                            vec![0.0f64; tile * nameless_cols],
                        )
                    },
                    |(main_tile, nameless_tile), (tile_index, out_tile)| {
                        let rows = out_tile.len();
                        // Contiguous rows step from the tile's first pair; chosen
                        // rows take each pair from its offset.
                        let mut next_pair = scored_rows.is_none().then(|| {
                            upper_triangle_pair_at(block_size, start_offset + tile_index * tile)
                        });
                        for row in 0..rows {
                            let (left, right) = match scored_rows {
                                Some(scored) => upper_triangle_pair_at(
                                    block_size,
                                    start_offset + scored[tile_index * tile + row] as usize,
                                ),
                                None => {
                                    let current = next_pair.expect("stepping holds a pair");
                                    next_pair = Some(if current.1 + 1 < block_size {
                                        (current.0, current.1 + 1)
                                    } else {
                                        (current.0 + 1, current.0 + 2)
                                    });
                                    current
                                }
                            };
                            let (s1, p1) = block_lookup[left];
                            let (s2, p2) = block_lookup[right];
                            let features = self.featurize_pair_data(s1, s2, p1, p2);
                            let main_row = &mut main_tile[row * main_cols..(row + 1) * main_cols];
                            for (dest, index) in main_row.iter_mut().zip(main_indices.iter()) {
                                *dest = features[*index];
                            }
                            if let Some(indices) = nameless_indices.as_ref() {
                                let nameless_row = &mut nameless_tile
                                    [row * nameless_cols..(row + 1) * nameless_cols];
                                for (dest, index) in nameless_row.iter_mut().zip(indices.iter()) {
                                    *dest = features[*index];
                                }
                            }
                        }
                        let main_positive =
                            main.probabilities_serial(&main_tile[..rows * main_cols], main_cols);
                        match nameless {
                            Some(booster) => {
                                let nameless_positive = booster.probabilities_serial(
                                    &nameless_tile[..rows * nameless_cols],
                                    nameless_cols,
                                );
                                for row in 0..rows {
                                    out_tile[row] = ((1.0 - main_positive[row])
                                        + (1.0 - nameless_positive[row]))
                                        / 2.0;
                                }
                            }
                            None => {
                                for row in 0..rows {
                                    out_tile[row] = 1.0 - main_positive[row];
                                }
                            }
                        }
                    },
                );
            })
        });
        Ok(out.into_pyarray(py))
    }

    /// Fill a block's condensed distance matrix `out` in one pass.
    ///
    /// Equals the chunked loop over `_constraint_labels_block_upper_triangle_indexed`
    /// and `score_block_upper_triangle_rows_indexed`. A pair's label is its
    /// override label if it has one, else its constraint value minus
    /// `large_integer` (NaN without a constraint). A labeled pair stores
    /// `label + large_integer`; an unlabeled pair stores the fused model
    /// distance. Pairs are visited in tiles of `row_band` rows by
    /// `column_block` columns, so one tile's records stay cached across its
    /// rows; each pair is computed exactly as before and written to its own
    /// offset. A tile's unlabeled pairs are scored together, so pairs that
    /// share name values or missing features share fixed splits. Returns
    /// the labeled and scored pair counts.
    #[pyo3(signature = (
        block_signature_indices,
        out,
        large_integer,
        override_offsets,
        override_labels,
        main_indices,
        main_booster,
        nameless_indices=None,
        nameless_booster=None,
        use_constraints=true,
        low_value=0.0,
        high_value=10000.0,
        dont_merge_cluster_seeds=true,
        incremental_dont_use_cluster_seeds=false,
        suppress_orcid=false,
        num_threads=None,
        row_band=64,
        column_block=128,
        orcid_name_waiver=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn fill_block_distances_indexed<'py>(
        &self,
        py: Python<'py>,
        block_signature_indices: Vec<u32>,
        mut out: numpy::PyReadwriteArray1<'py, f64>,
        large_integer: f64,
        override_offsets: PyReadonlyArray1<'py, i64>,
        override_labels: PyReadonlyArray1<'py, f64>,
        main_indices: Vec<usize>,
        main_booster: PyRef<'py, RustLightGBMBooster>,
        nameless_indices: Option<Vec<usize>>,
        nameless_booster: Option<PyRef<'py, RustLightGBMBooster>>,
        use_constraints: bool,
        low_value: f64,
        high_value: f64,
        dont_merge_cluster_seeds: bool,
        incremental_dont_use_cluster_seeds: bool,
        suppress_orcid: bool,
        num_threads: Option<usize>,
        row_band: usize,
        column_block: usize,
        orcid_name_waiver: Option<(usize, f64)>,
    ) -> PyResult<(usize, usize)> {
        let orcid_name_waiver = checked_orcid_name_waiver(orcid_name_waiver)?;
        let signature_ids = self.signature_id_order();
        let signature_count = signature_ids.len();
        let mut feature_lookup: Vec<(&SignatureData, &PaperData)> =
            Vec::with_capacity(block_signature_indices.len());
        let mut constraint_lookup: Vec<(&str, &SignatureData)> =
            Vec::with_capacity(block_signature_indices.len());
        for signature_index in block_signature_indices.iter() {
            let global_idx = *signature_index as usize;
            if global_idx >= signature_count {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "block signature index out of range: index={} signature_count={}",
                    global_idx, signature_count
                )));
            }
            let signature_id = &signature_ids[global_idx];
            let signature = self
                .signatures
                .get(signature_id)
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(signature_id.clone()))?;
            let paper = self.papers.get(&signature.paper_id).ok_or_else(|| {
                pyo3::exceptions::PyKeyError::new_err(signature.paper_id.to_string())
            })?;
            feature_lookup.push((signature, paper));
            constraint_lookup.push((signature_id.as_str(), signature));
        }
        let block_size = feature_lookup.len();
        let total_pairs = upper_triangle_total_pairs(block_size);
        let out_slice = out.as_slice_mut()?;
        if out_slice.len() != total_pairs {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "out holds {} values, the block has {} pairs",
                out_slice.len(),
                total_pairs
            )));
        }
        let override_offsets = override_offsets.as_slice()?;
        let override_labels = override_labels.as_slice()?;
        if override_offsets.len() != override_labels.len()
            || override_offsets.windows(2).any(|pair| pair[0] >= pair[1])
            || override_offsets
                .iter()
                .any(|offset| *offset < 0 || *offset as usize >= total_pairs)
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "override offsets must be strictly increasing pair offsets with one label each",
            ));
        }
        if row_band == 0 || column_block == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "row_band and column_block must be positive",
            ));
        }
        let full_cols = self.full_feature_count();
        let main_indices = resolve_feature_indices("main_indices", Some(main_indices), full_cols)?;
        let nameless_indices = match nameless_indices {
            Some(indices) => Some(resolve_feature_indices(
                "nameless_indices",
                Some(indices),
                full_cols,
            )?),
            None => None,
        };
        if nameless_indices.is_some() != nameless_booster.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "nameless_indices and nameless_booster must be given together",
            ));
        }
        let main: &RustLightGBMBooster = &main_booster;
        let nameless: Option<&RustLightGBMBooster> = nameless_booster.as_deref();
        if main.feature_width() != main_indices.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "main booster expects {} features, got {} main_indices",
                main.feature_width(),
                main_indices.len()
            )));
        }
        let main_cols = main_indices.len();
        let nameless_cols = nameless_indices.as_ref().map_or(0, Vec::len);
        if let Some(booster) = nameless {
            if booster.feature_width() != nameless_cols {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "nameless booster expects {} features, got {} nameless_indices",
                    booster.feature_width(),
                    nameless_cols
                )));
            }
        }
        if block_size <= 1 {
            return Ok((0, 0));
        }
        // Tiles of the upper triangle: row bands by aligned column blocks.
        let mut tiles: Vec<(usize, usize, usize, usize)> = Vec::new();
        for band_start in (0..block_size - 1).step_by(row_band) {
            let band_end = (band_start + row_band).min(block_size - 1);
            let first_block = (band_start + 1) / column_block;
            let mut column_start = first_block * column_block;
            while column_start < block_size {
                let column_end = (column_start + column_block).min(block_size);
                tiles.push((band_start, band_end, column_start, column_end));
                column_start = column_end;
            }
        }
        let (main_spec, nameless_spec) = pair_scoring_specializations(
            &main_indices,
            main,
            nameless
                .zip(nameless_indices.as_deref())
                .map(|(booster, indices)| (indices, booster)),
        );
        let out_ptr = SharedOutput(out_slice.as_mut_ptr());
        let labeled = std::sync::atomic::AtomicUsize::new(0);
        let scored_total = std::sync::atomic::AtomicUsize::new(0);
        py.allow_threads(|| {
            install_with_optional_rayon_pool(num_threads, || {
                let keys = use_constraints.then(|| {
                    let mut keys = self.constraint_keys(&constraint_lookup);
                    if let (Some((min_full_names, max_conflict_share)), false) =
                        (orcid_name_waiver, suppress_orcid)
                    {
                        keys.orcid_name_waivers = Self::orcid_name_waivers(
                            &keys,
                            &constraint_lookup,
                            min_full_names,
                            max_conflict_share,
                        );
                    }
                    keys
                });
                tiles.par_iter().for_each_init(
                    <(TileNameMemo, Vec<f64>, TileConflictMemo)>::default,
                    |(memo, specter_values, conflicts),
                     &(band_start, band_end, column_start, column_end)| {
                        if let Some(keys) = keys.as_ref() {
                            conflicts.begin_tile(
                                &keys.name_ids,
                                band_start..band_end,
                                column_start..column_end,
                            );
                        }
                        ONE_PASS_BUFFERS.with(|buffers| {
                            let mut buffers = buffers.borrow_mut();
                            let (scored, main_rows, nameless_rows) = &mut *buffers;
                            let out_ptr = &out_ptr;
                            scored.clear();
                            let mut tile_labeled = 0usize;
                            for left in band_start..band_end {
                                let first_right = column_start.max(left + 1);
                                if first_right >= column_end {
                                    continue;
                                }
                                // offset(left, right) = row_base + right.
                                let row_base = left * block_size - left * (left + 1) / 2 - left - 1;
                                let first_offset = (row_base + first_right) as i64;
                                let mut next_override = override_offsets
                                    .partition_point(|offset| *offset < first_offset);
                                for right in first_right..column_end {
                                    let offset = row_base + right;
                                    let override_label = if next_override < override_offsets.len()
                                        && override_offsets[next_override] as usize == offset
                                    {
                                        next_override += 1;
                                        Some(override_labels[next_override - 1])
                                    } else {
                                        None
                                    };
                                    let label = match override_label {
                                        Some(label) => label,
                                        None => keys
                                            .as_ref()
                                            .and_then(|keys| {
                                                self.constraint_value_from_keys_with(
                                                    keys,
                                                    left,
                                                    right,
                                                    low_value,
                                                    high_value,
                                                    dont_merge_cluster_seeds,
                                                    incremental_dont_use_cluster_seeds,
                                                    suppress_orcid,
                                                    || {
                                                        conflicts.conflict(
                                                            left - band_start,
                                                            right - column_start,
                                                            || {
                                                                Self::keyed_names_conflict(
                                                                    keys, left, right,
                                                                )
                                                            },
                                                        )
                                                    },
                                                )
                                            })
                                            .map_or(f64::NAN, |value| value - large_integer),
                                    };
                                    if label.is_nan() {
                                        scored.push((left as u32, right as u32, offset));
                                    } else {
                                        // SAFETY: offsets are below total_pairs and each pair
                                        // belongs to exactly one tile.
                                        unsafe { out_ptr.write(offset, label + large_integer) };
                                        tile_labeled += 1;
                                    }
                                }
                            }
                            labeled.fetch_add(tile_labeled, std::sync::atomic::Ordering::Relaxed);
                            scored_total
                                .fetch_add(scored.len(), std::sync::atomic::Ordering::Relaxed);
                            if scored.is_empty() {
                                return;
                            }
                            memo.begin_tile(
                                feature_lookup[band_start..band_end]
                                    .iter()
                                    .map(|entry| entry.0),
                                feature_lookup[column_start..column_end]
                                    .iter()
                                    .map(|entry| entry.0),
                            );
                            // Bounded batches keep each thread's feature buffers small.
                            for batch in scored.chunks(ONE_PASS_SCORING_BATCH) {
                                let rows = batch.len();
                                main_rows.resize(rows * main_cols, 0.0);
                                nameless_rows.resize(rows * nameless_cols, 0.0);
                                // SPECTER first, apart from the other features, so
                                // the tile's vectors stay cached across its rows.
                                specter_values.clear();
                                specter_values.extend(batch.iter().map(|&(left, right, _)| {
                                    specter_pair_feature(
                                        feature_lookup[left as usize].1,
                                        feature_lookup[right as usize].1,
                                    )
                                }));
                                for (row, &(left, right, _)) in batch.iter().enumerate() {
                                    let (s1, p1) = feature_lookup[left as usize];
                                    let (s2, p2) = feature_lookup[right as usize];
                                    let names = memo.features(
                                        left as usize - band_start,
                                        right as usize - column_start,
                                        s1,
                                        s2,
                                    );
                                    let features = self.featurize_pair_data_named(
                                        s1,
                                        s2,
                                        p1,
                                        p2,
                                        true,
                                        &names,
                                        Some(specter_values[row]),
                                    );
                                    let main_row =
                                        &mut main_rows[row * main_cols..(row + 1) * main_cols];
                                    for (dest, index) in
                                        main_row.iter_mut().zip(main_indices.iter())
                                    {
                                        *dest = features[*index];
                                    }
                                    if let Some(indices) = nameless_indices.as_ref() {
                                        let nameless_row = &mut nameless_rows
                                            [row * nameless_cols..(row + 1) * nameless_cols];
                                        for (dest, index) in
                                            nameless_row.iter_mut().zip(indices.iter())
                                        {
                                            *dest = features[*index];
                                        }
                                    }
                                }
                                let main_positive = main.probabilities_specialized(
                                    &main_rows[..rows * main_cols],
                                    main_cols,
                                    main_spec.as_ref(),
                                );
                                let nameless_positive = nameless.map(|booster| {
                                    booster.probabilities_specialized(
                                        &nameless_rows[..rows * nameless_cols],
                                        nameless_cols,
                                        nameless_spec.as_ref(),
                                    )
                                });
                                for (row, &(_, _, offset)) in batch.iter().enumerate() {
                                    let distance = match nameless_positive.as_ref() {
                                        Some(nameless_positive) => {
                                            ((1.0 - main_positive[row])
                                                + (1.0 - nameless_positive[row]))
                                                / 2.0
                                        }
                                        None => 1.0 - main_positive[row],
                                    };
                                    // SAFETY: as above.
                                    unsafe { out_ptr.write(offset, distance) };
                                }
                            }
                        })
                    },
                );
            })
        });
        Ok((labeled.into_inner(), scored_total.into_inner()))
    }

    /// Prepare the consumed condensed buffer after corrections read its raw distances.
    #[staticmethod]
    fn _transform_linkage_distances<'py>(
        py: Python<'py>,
        mut distances: numpy::PyReadwriteArray1<'py, f64>,
        sentinel: f64,
        barrier: f64,
        bonus: f64,
        close_distance: f64,
    ) -> PyResult<()> {
        let distances = distances.as_slice_mut()?;
        // Run on the linkage worker. The shared pool may be scoring the next block.
        py.allow_threads(|| {
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx")]
            unsafe fn transform_avx<const WITH_BONUS: bool>(
                distances: &mut [f64],
                sentinel: f64,
                barrier: f64,
                bonus: f64,
                close_distance: f64,
            ) -> &mut [f64] {
                use std::arch::x86_64::{
                    _mm256_add_pd, _mm256_blendv_pd, _mm256_cmp_pd, _mm256_loadu_pd,
                    _mm256_set1_pd, _mm256_storeu_pd, _CMP_EQ_OQ, _CMP_GE_OQ,
                };

                let sentinel = _mm256_set1_pd(sentinel);
                let barrier = _mm256_set1_pd(barrier);
                let bonus = _mm256_set1_pd(bonus);
                let close_distance = _mm256_set1_pd(close_distance);
                let mut chunks = distances.chunks_exact_mut(4);
                for chunk in chunks.by_ref() {
                    let raw = _mm256_loadu_pd(chunk.as_ptr());
                    let hard = _mm256_cmp_pd(raw, sentinel, _CMP_EQ_OQ);
                    let shifted = if WITH_BONUS {
                        let distant = _mm256_cmp_pd(raw, close_distance, _CMP_GE_OQ);
                        _mm256_blendv_pd(raw, _mm256_add_pd(raw, bonus), distant)
                    } else {
                        raw
                    };
                    _mm256_storeu_pd(chunk.as_mut_ptr(), _mm256_blendv_pd(shifted, barrier, hard));
                }
                chunks.into_remainder()
            }

            let tail = distances;
            #[cfg(target_arch = "x86_64")]
            let tail = if std::arch::is_x86_feature_detected!("avx") {
                // SAFETY: AVX is available and the kernel reads and writes only full chunks.
                unsafe {
                    if bonus > 0.0 {
                        transform_avx::<true>(tail, sentinel, barrier, bonus, close_distance)
                    } else {
                        transform_avx::<false>(tail, sentinel, barrier, bonus, close_distance)
                    }
                }
            } else {
                tail
            };
            for distance in tail {
                if *distance == sentinel {
                    *distance = barrier;
                } else if bonus > 0.0 && *distance >= close_distance {
                    *distance += bonus;
                }
            }
        });
        Ok(())
    }

    #[pyo3(
        signature = (
            left_signature_indices,
            right_signature_indices,
            row_indices,
            row_count,
            matrix_indices = None,
            aggregate_indices = None,
            num_threads = None,
            nan_value = f64::NAN,
            aggregate_nan_value = None,
            emit_matrix = true
        )
    )]
    fn linker_pair_index_arrays_and_aggregate_stats<'py>(
        &self,
        py: Python<'py>,
        left_signature_indices: PyReadonlyArray1<'py, u32>,
        right_signature_indices: PyReadonlyArray1<'py, u32>,
        row_indices: PyReadonlyArray1<'py, u32>,
        row_count: usize,
        matrix_indices: Option<Vec<usize>>,
        aggregate_indices: Option<Vec<usize>>,
        num_threads: Option<usize>,
        nan_value: f64,
        aggregate_nan_value: Option<f64>,
        emit_matrix: bool,
    ) -> PyResult<(
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray1<u32>>,
        Bound<'py, PyArray2<u64>>,
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
    )> {
        let left_indices = left_signature_indices.as_slice()?;
        let right_indices = right_signature_indices.as_slice()?;
        let owner_row_indices = row_indices.as_slice()?;
        let pair_count = left_indices.len();
        if right_indices.len() != pair_count || owner_row_indices.len() != pair_count {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "left_signature_indices, right_signature_indices, and row_indices must have equal length: left={} right={} rows={}",
                left_indices.len(),
                right_indices.len(),
                owner_row_indices.len()
            )));
        }

        let lookup = py.allow_threads(|| {
            install_with_optional_rayon_pool(num_threads, || {
                self.adaptive_signature_paper_lookup_for_indices(left_indices, right_indices)
            })
        })?;
        for row_index in owner_row_indices.iter() {
            let bounded = *row_index as usize;
            if bounded >= row_count {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "row index out of range: row_index={} row_count={}",
                    bounded, row_count
                )));
            }
        }

        let full_cols = self.full_feature_count();
        if !emit_matrix {
            let resolved_aggregate_indices =
                resolve_feature_indices("aggregate_indices", aggregate_indices, full_cols)?;
            let resolved_aggregate_nan_value = aggregate_nan_value.unwrap_or(nan_value);
            let row_ranges = Self::pair_aggregate_row_ranges(owner_row_indices);
            let aggregate_cols = resolved_aggregate_indices.len();
            let aggregate_buffers = py.allow_threads(|| {
                let compute = || match &lookup {
                    BorrowedSignaturePaperLookup::Dense(dense_lookup) => self
                        .aggregate_pair_index_arrays(
                            left_indices,
                            right_indices,
                            owner_row_indices,
                            row_ranges.as_deref(),
                            row_count,
                            &resolved_aggregate_indices,
                            resolved_aggregate_nan_value,
                            &|index| {
                                dense_lookup[index as usize].expect(
                                    "dense signature index was validated before aggregation",
                                )
                            },
                        ),
                    BorrowedSignaturePaperLookup::Compact {
                        lookup: compact_lookup,
                        left_indices: compact_left,
                        right_indices: compact_right,
                    } => self.aggregate_pair_index_arrays(
                        compact_left,
                        compact_right,
                        owner_row_indices,
                        row_ranges.as_deref(),
                        row_count,
                        &resolved_aggregate_indices,
                        resolved_aggregate_nan_value,
                        &|index| compact_lookup[index as usize],
                    ),
                };
                install_with_optional_rayon_pool(num_threads, compute)
            });
            let matrix_array = numpy::ndarray::Array2::<f64>::zeros((pair_count, 0));
            let valid_counts_array = numpy::ndarray::Array2::from_shape_vec(
                (row_count, aggregate_cols),
                aggregate_buffers.valid_counts,
            )
            .map_err(|err| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "Failed to build aggregate valid counts matrix: {}",
                    err
                ))
            })?;
            let sums_array = numpy::ndarray::Array2::from_shape_vec(
                (row_count, aggregate_cols),
                aggregate_buffers.sums,
            )
            .map_err(|err| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "Failed to build aggregate sums matrix: {}",
                    err
                ))
            })?;
            let mins_array = numpy::ndarray::Array2::from_shape_vec(
                (row_count, aggregate_cols),
                aggregate_buffers.mins,
            )
            .map_err(|err| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "Failed to build aggregate mins matrix: {}",
                    err
                ))
            })?;
            let maxs_array = numpy::ndarray::Array2::from_shape_vec(
                (row_count, aggregate_cols),
                aggregate_buffers.maxs,
            )
            .map_err(|err| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "Failed to build aggregate maxs matrix: {}",
                    err
                ))
            })?;
            return Ok((
                matrix_array.into_pyarray(py),
                numpy::ndarray::Array1::from_vec(aggregate_buffers.counts).into_pyarray(py),
                valid_counts_array.into_pyarray(py),
                sums_array.into_pyarray(py),
                mins_array.into_pyarray(py),
                maxs_array.into_pyarray(py),
            ));
        }

        let index_selection =
            resolve_matrix_aggregate_indices(matrix_indices, aggregate_indices, full_cols)?;
        let resolved_matrix_indices = index_selection.matrix_indices;
        let resolved_aggregate_indices = index_selection.aggregate_indices;
        let aggregate_matrix_positions = index_selection.aggregate_matrix_positions;

        let out_cols = resolved_matrix_indices.len();
        let aggregate_cols = resolved_aggregate_indices.len();
        let resolved_aggregate_nan_value = aggregate_nan_value.unwrap_or(nan_value);
        // Preserve raw NaNs until aggregate statistics have applied their own
        // missing-value policy. The returned matrix policy is applied below.
        let mut matrix_buffer = py.allow_threads(|| {
            let compute = || match &lookup {
                BorrowedSignaturePaperLookup::Dense(dense_lookup) => self
                    .featurize_pair_index_arrays_matrix(
                        left_indices,
                        right_indices,
                        &resolved_matrix_indices,
                        f64::NAN,
                        &|index| {
                            dense_lookup[index as usize]
                                .expect("dense signature index was validated before featurization")
                        },
                    ),
                BorrowedSignaturePaperLookup::Compact {
                    lookup: compact_lookup,
                    left_indices: compact_left,
                    right_indices: compact_right,
                } => self.featurize_pair_index_arrays_matrix(
                    compact_left,
                    compact_right,
                    &resolved_matrix_indices,
                    f64::NAN,
                    &|index| compact_lookup[index as usize],
                ),
            };
            install_with_optional_rayon_pool(num_threads, compute)
        });

        let mut counts = vec![0_u32; row_count];
        let mut valid_counts = vec![0_u64; row_count * aggregate_cols];
        let mut sums = vec![0.0_f64; row_count * aggregate_cols];
        let mut mins = vec![f64::INFINITY; row_count * aggregate_cols];
        let mut maxs = vec![f64::NEG_INFINITY; row_count * aggregate_cols];
        if aggregate_cols > 0 {
            for (pair_offset, row_index) in owner_row_indices.iter().enumerate() {
                let row_offset = *row_index as usize;
                counts[row_offset] = counts[row_offset].saturating_add(1);
                let matrix_row_start = pair_offset * out_cols;
                let aggregate_row_start = row_offset * aggregate_cols;
                for (aggregate_position, matrix_position) in
                    aggregate_matrix_positions.iter().enumerate()
                {
                    let stats_index = aggregate_row_start + aggregate_position;
                    Self::update_pair_aggregate_cell(
                        &mut valid_counts[stats_index],
                        &mut sums[stats_index],
                        &mut mins[stats_index],
                        &mut maxs[stats_index],
                        matrix_buffer[matrix_row_start + *matrix_position],
                        resolved_aggregate_nan_value,
                    );
                }
            }
        } else {
            for row_index in owner_row_indices.iter() {
                counts[*row_index as usize] = counts[*row_index as usize].saturating_add(1);
            }
        }

        if !nan_value.is_nan() {
            py.allow_threads(|| {
                matrix_buffer.par_iter_mut().for_each(|value| {
                    if value.is_nan() {
                        *value = nan_value;
                    }
                });
            });
        }

        let matrix_array =
            numpy::ndarray::Array2::from_shape_vec((pair_count, out_cols), matrix_buffer).map_err(
                |err| {
                    pyo3::exceptions::PyRuntimeError::new_err(format!(
                        "Failed to build pair feature matrix: {}",
                        err
                    ))
                },
            )?;
        let valid_counts_array =
            numpy::ndarray::Array2::from_shape_vec((row_count, aggregate_cols), valid_counts)
                .map_err(|err| {
                    pyo3::exceptions::PyRuntimeError::new_err(format!(
                        "Failed to build aggregate valid counts matrix: {}",
                        err
                    ))
                })?;
        let sums_array = numpy::ndarray::Array2::from_shape_vec((row_count, aggregate_cols), sums)
            .map_err(|err| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "Failed to build aggregate sums matrix: {}",
                    err
                ))
            })?;
        let mins_array = numpy::ndarray::Array2::from_shape_vec((row_count, aggregate_cols), mins)
            .map_err(|err| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "Failed to build aggregate mins matrix: {}",
                    err
                ))
            })?;
        let maxs_array = numpy::ndarray::Array2::from_shape_vec((row_count, aggregate_cols), maxs)
            .map_err(|err| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "Failed to build aggregate maxs matrix: {}",
                    err
                ))
            })?;
        Ok((
            matrix_array.into_pyarray(py),
            numpy::ndarray::Array1::from_vec(counts).into_pyarray(py),
            valid_counts_array.into_pyarray(py),
            sums_array.into_pyarray(py),
            mins_array.into_pyarray(py),
            maxs_array.into_pyarray(py),
        ))
    }

    /// Score index-array pairs with native boosters and build row aggregates
    /// in one fused pass.
    ///
    /// Returns `(distances, counts, valid_counts, sums, mins, maxs)`. The
    /// distances equal `_predict_pairwise_model_distances` over the matrix
    /// that `linker_pair_index_arrays_and_aggregate_stats` returns for the
    /// model columns with `nan_value` applied; a pair with a label is not
    /// scored and reads `0.0`. The aggregates equal that call's: the raw
    /// feature values walked in pair order under `aggregate_nan_value`.
    #[pyo3(signature = (
        left_signature_indices,
        right_signature_indices,
        row_indices,
        row_count,
        main_indices,
        main_booster,
        nameless_indices = None,
        nameless_booster = None,
        aggregate_indices = None,
        pair_labels = None,
        num_threads = None,
        nan_value = f64::NAN,
        aggregate_nan_value = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn score_linker_pair_index_arrays_and_aggregate_stats<'py>(
        &self,
        py: Python<'py>,
        left_signature_indices: PyReadonlyArray1<'py, u32>,
        right_signature_indices: PyReadonlyArray1<'py, u32>,
        row_indices: PyReadonlyArray1<'py, u32>,
        row_count: usize,
        main_indices: Vec<usize>,
        main_booster: PyRef<'py, RustLightGBMBooster>,
        nameless_indices: Option<Vec<usize>>,
        nameless_booster: Option<PyRef<'py, RustLightGBMBooster>>,
        aggregate_indices: Option<Vec<usize>>,
        pair_labels: Option<PyReadonlyArray1<'py, f64>>,
        num_threads: Option<usize>,
        nan_value: f64,
        aggregate_nan_value: Option<f64>,
    ) -> PyResult<(
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<u32>>,
        Bound<'py, PyArray2<u64>>,
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
    )> {
        let left_indices = left_signature_indices.as_slice()?;
        let right_indices = right_signature_indices.as_slice()?;
        let owner_row_indices = row_indices.as_slice()?;
        let pair_count = left_indices.len();
        if right_indices.len() != pair_count || owner_row_indices.len() != pair_count {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "left_signature_indices, right_signature_indices, and row_indices must have equal length: left={} right={} rows={}",
                left_indices.len(),
                right_indices.len(),
                owner_row_indices.len()
            )));
        }
        let labels = match pair_labels.as_ref() {
            Some(values) => {
                let slice = values.as_slice()?;
                if slice.len() != pair_count {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "pair_labels length must match the pair count: labels={} pairs={}",
                        slice.len(),
                        pair_count
                    )));
                }
                Some(slice)
            }
            None => None,
        };
        for row_index in owner_row_indices.iter() {
            let bounded = *row_index as usize;
            if bounded >= row_count {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "row index out of range: row_index={} row_count={}",
                    bounded, row_count
                )));
            }
        }
        let full_cols = self.full_feature_count();
        let main_indices = resolve_feature_indices("main_indices", Some(main_indices), full_cols)?;
        let nameless_indices = match nameless_indices {
            Some(indices) => Some(resolve_feature_indices(
                "nameless_indices",
                Some(indices),
                full_cols,
            )?),
            None => None,
        };
        if nameless_indices.is_some() != nameless_booster.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "nameless_indices and nameless_booster must be given together",
            ));
        }
        let main: &RustLightGBMBooster = &main_booster;
        if main.feature_width() != main_indices.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "main booster expects {} features, got {} main_indices",
                main.feature_width(),
                main_indices.len()
            )));
        }
        let nameless = nameless_indices.as_deref().zip(nameless_booster.as_deref());
        if let Some((indices, booster)) = nameless {
            if booster.feature_width() != indices.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "nameless booster expects {} features, got {} nameless_indices",
                    booster.feature_width(),
                    indices.len()
                )));
            }
        }
        let aggregate_indices =
            resolve_feature_indices("aggregate_indices", aggregate_indices, full_cols)?;
        let aggregate_cols = aggregate_indices.len();
        // The pool splits the aggregate buffer by tile, so it keeps one value
        // per pair even when no aggregates are asked for.
        let aggregate_stride = aggregate_cols.max(1);
        let resolved_aggregate_nan_value = aggregate_nan_value.unwrap_or(nan_value);

        let lookup = py.allow_threads(|| {
            install_with_optional_rayon_pool(num_threads, || {
                self.adaptive_signature_paper_lookup_for_indices(left_indices, right_indices)
            })
        })?;
        let (distances, aggregates) = py.allow_threads(|| {
            let score = || match &lookup {
                BorrowedSignaturePaperLookup::Dense(dense_lookup) => self.score_linker_pairs_tiled(
                    left_indices,
                    right_indices,
                    labels,
                    &main_indices,
                    main,
                    nameless,
                    &aggregate_indices,
                    aggregate_stride,
                    nan_value,
                    &|index| {
                        dense_lookup[index as usize]
                            .expect("dense signature index was validated before scoring")
                    },
                ),
                BorrowedSignaturePaperLookup::Compact {
                    lookup: compact_lookup,
                    left_indices: compact_left,
                    right_indices: compact_right,
                } => self.score_linker_pairs_tiled(
                    compact_left,
                    compact_right,
                    labels,
                    &main_indices,
                    main,
                    nameless,
                    &aggregate_indices,
                    aggregate_stride,
                    nan_value,
                    &|index| compact_lookup[index as usize],
                ),
            };
            let (distances, aggregate_values) =
                install_with_optional_rayon_pool(num_threads, score);
            // The aggregates walk the pairs in order, as the matrix path does.
            let mut out = Self::empty_pair_aggregate_buffers(row_count, aggregate_cols);
            for (pair_offset, row_index) in owner_row_indices.iter().enumerate() {
                let row_offset = *row_index as usize;
                out.counts[row_offset] = out.counts[row_offset].saturating_add(1);
                let value_start = pair_offset * aggregate_stride;
                let stats_start = row_offset * aggregate_cols;
                for position in 0..aggregate_cols {
                    Self::update_pair_aggregate_cell(
                        &mut out.valid_counts[stats_start + position],
                        &mut out.sums[stats_start + position],
                        &mut out.mins[stats_start + position],
                        &mut out.maxs[stats_start + position],
                        aggregate_values[value_start + position],
                        resolved_aggregate_nan_value,
                    );
                }
            }
            (distances, out)
        });
        Ok((
            distances.into_pyarray(py),
            aggregates.counts.into_pyarray(py),
            rows_matrix(
                py,
                row_count,
                aggregate_cols,
                aggregates.valid_counts,
                "aggregate valid counts",
            )?,
            rows_matrix(
                py,
                row_count,
                aggregate_cols,
                aggregates.sums,
                "aggregate sums",
            )?,
            rows_matrix(
                py,
                row_count,
                aggregate_cols,
                aggregates.mins,
                "aggregate mins",
            )?,
            rows_matrix(
                py,
                row_count,
                aggregate_cols,
                aggregates.maxs,
                "aggregate maxs",
            )?,
        ))
    }

    #[pyo3(
        signature = (
            block_signature_indices,
            start_offset = 0,
            max_pairs = None,
            selected_indices = None,
            num_threads = None,
            nan_value = f64::NAN
        )
    )]
    fn featurize_block_upper_triangle_matrix_indexed<'py>(
        &self,
        py: Python<'py>,
        block_signature_indices: Vec<u32>,
        start_offset: usize,
        max_pairs: Option<usize>,
        selected_indices: Option<Vec<usize>>,
        num_threads: Option<usize>,
        nan_value: f64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let signature_ids = self.signature_id_order();
        let signature_count = signature_ids.len();
        for signature_index in block_signature_indices.iter() {
            let global_idx = *signature_index as usize;
            if global_idx >= signature_count {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "block signature index out of range: index={} signature_count={}",
                    global_idx, signature_count
                )));
            }
        }
        let full_cols = self.full_feature_count();
        let indices = resolve_feature_indices("selected_indices", selected_indices, full_cols)?;
        let out_cols = indices.len();

        let mut block_lookup: Vec<(&SignatureData, &PaperData)> =
            Vec::with_capacity(block_signature_indices.len());
        for signature_index in block_signature_indices.iter() {
            let global_idx = *signature_index as usize;
            let signature_id = &signature_ids[global_idx];
            let signature = self
                .signatures
                .get(signature_id)
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(signature_id.clone()))?;
            let paper = self.papers.get(&signature.paper_id).ok_or_else(|| {
                pyo3::exceptions::PyKeyError::new_err(signature.paper_id.to_string())
            })?;
            block_lookup.push((signature, paper));
        }

        let local_pairs = upper_triangle_pairs_for_range(
            block_lookup.len(),
            start_offset,
            max_pairs,
            num_threads,
        )?;
        let row_count = local_pairs.len();
        if row_count == 0 {
            let empty = numpy::ndarray::Array2::<f64>::zeros((0, out_cols));
            return Ok(empty.into_pyarray(py));
        }

        if out_cols == 0 {
            let empty_cols = numpy::ndarray::Array2::<f64>::zeros((row_count, 0));
            return Ok(empty_cols.into_pyarray(py));
        }

        let out = py.allow_threads(|| {
            let compute = || {
                let mut buffer = vec![0.0_f64; row_count * out_cols];
                buffer
                    .par_chunks_mut(out_cols)
                    .zip(local_pairs.par_iter())
                    .for_each(|(out_row, (left_idx, right_idx))| {
                        let (s1, p1) = block_lookup[*left_idx];
                        let (s2, p2) = block_lookup[*right_idx];
                        let row = self.featurize_pair_data(s1, s2, p1, p2);
                        for (dest, idx) in out_row.iter_mut().zip(indices.iter()) {
                            let mut value = row[*idx];
                            if value.is_nan() && !nan_value.is_nan() {
                                value = nan_value;
                            }
                            *dest = value;
                        }
                    });
                buffer
            };
            install_with_optional_rayon_pool(num_threads, compute)
        });

        let array =
            numpy::ndarray::Array2::from_shape_vec((row_count, out_cols), out).map_err(|err| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "Failed to build output matrix: {}",
                    err
                ))
            })?;
        Ok(array.into_pyarray(py))
    }
}
