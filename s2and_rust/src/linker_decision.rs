use crate::HashMap;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

#[repr(i64)]
enum Status {
    Gate,
    GateNameConflict,
    Required,
    Orcid,
    AllVetoed,
    NoCandidate,
}

struct GroupRows {
    offsets: Vec<i64>,
    rows: Vec<i64>,
    ranked: Vec<i64>,
}

type PyGroupRows<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
);

impl GroupRows {
    fn new(query_count: usize, row_count: usize) -> Self {
        let mut offsets = Vec::with_capacity(query_count + 1);
        offsets.push(0);
        Self {
            offsets,
            rows: Vec::with_capacity(row_count),
            ranked: Vec::with_capacity(row_count),
        }
    }

    fn into_arrays(self, py: Python<'_>) -> PyGroupRows<'_> {
        (
            self.offsets.into_pyarray(py),
            self.rows.into_pyarray(py),
            self.ranked.into_pyarray(py),
        )
    }
}

#[derive(Default)]
struct Masks<'a> {
    required: Option<&'a [bool]>,
    orcid: Option<&'a [bool]>,
    vetoed: Option<&'a [bool]>,
    name_conflict: Option<&'a [bool]>,
    excluded: Option<&'a [bool]>,
}

fn marked(mask: Option<&[bool]>, row: i64) -> bool {
    mask.is_some_and(|values| values[row as usize])
}

struct Ranking {
    all: GroupRows,
    eligible: Option<GroupRows>,
    decisions: Vec<i64>,
    margins: Vec<f64>,
}

fn rank_candidates(
    queries: &[i64],
    probabilities: &[f64],
    ranks: Option<&[i64]>,
    keys: Option<&[String]>,
    masks: Masks<'_>,
) -> Ranking {
    let mut query_positions = HashMap::default();
    let mut offsets = vec![0_i64];
    let mut positions = Vec::with_capacity(queries.len());
    for &query in queries {
        let position = *query_positions.entry(query).or_insert_with(|| {
            offsets.push(0);
            offsets.len() - 2
        });
        offsets[position + 1] += 1;
        positions.push(position);
    }
    for position in 1..offsets.len() {
        offsets[position] += offsets[position - 1];
    }
    let mut next = offsets[..offsets.len() - 1].to_vec();
    let mut rows = vec![0_i64; queries.len()];
    for (row, position) in positions.into_iter().enumerate() {
        rows[next[position] as usize] = row as i64;
        next[position] += 1;
    }

    let query_count = offsets.len() - 1;
    let mut ranked = rows.clone();
    let mut eligible = (masks.vetoed.is_some() || masks.excluded.is_some())
        .then(|| GroupRows::new(query_count, rows.len()));
    let mut decisions = Vec::with_capacity(query_count * 6);
    let mut margins = Vec::with_capacity(query_count);
    let is_allowed = |row| !marked(masks.excluded, row);
    let is_eligible = |row| is_allowed(row) && !marked(masks.vetoed, row);

    for bounds in offsets.windows(2) {
        let range = bounds[0] as usize..bounds[1] as usize;
        let group = &rows[range.clone()];
        let ordered = &mut ranked[range];
        ordered.sort_unstable_by(|&a, &b| {
            let (a, b) = (a as usize, b as usize);
            probabilities[b]
                .partial_cmp(&probabilities[a])
                .unwrap_or_else(|| probabilities[a].is_nan().cmp(&probabilities[b].is_nan()))
                .then_with(|| ranks.map_or(std::cmp::Ordering::Equal, |r| r[a].cmp(&r[b])))
                .then_with(|| keys.map_or(std::cmp::Ordering::Equal, |k| k[a].cmp(&k[b])))
                .then_with(|| a.cmp(&b))
        });

        let mut required_count = 0;
        let mut excluded_count = 0;
        let (mut allowed, mut required, mut orcid) = (None, None, None);
        let mut candidates = [-1, -1];
        let mut count = 0;
        for &row in ordered.iter() {
            if !is_allowed(row) {
                excluded_count += 1;
                continue;
            }
            allowed.get_or_insert(row);
            if marked(masks.required, row) {
                required.get_or_insert(row);
                required_count += 1;
            }
            if marked(masks.orcid, row) {
                orcid.get_or_insert(row);
            }
            if is_eligible(row) {
                if let Some(slot) = candidates.get_mut(count) {
                    *slot = row;
                }
                count += 1;
            }
        }
        if let Some(filter) = &mut eligible {
            filter
                .rows
                .extend(group.iter().copied().filter(|&row| is_eligible(row)));
            filter
                .ranked
                .extend(ordered.iter().copied().filter(|&row| is_eligible(row)));
            filter.offsets.push(filter.rows.len() as i64);
        }

        // Forced evidence takes precedence. An all-vetoed query still reports its best allowed score.
        let (best, runner, status) = if let Some(best) = required.or(orcid) {
            let runner = candidates[usize::from(candidates[0] == best)];
            let status = if required.is_some() {
                Status::Required
            } else {
                Status::Orcid
            };
            (best, runner, status)
        } else if count > 0 {
            let [best, runner] = candidates;
            let status = if marked(masks.name_conflict, best) {
                Status::GateNameConflict
            } else {
                Status::Gate
            };
            (best, runner, status)
        } else if let Some(best) = allowed {
            let runner = ordered
                .iter()
                .copied()
                .find(|&row| row != best && is_allowed(row))
                .unwrap_or(-1);
            (best, runner, Status::AllVetoed)
        } else {
            (-1, -1, Status::NoCandidate)
        };
        // Judging keeps the first eligible row at the highest score for a different component.
        let mut distinct = -1;
        if let Some(keys) = keys.filter(|_| best >= 0) {
            let mut score = f64::NEG_INFINITY;
            for &row in ordered.iter() {
                let probability = probabilities[row as usize];
                if distinct >= 0 && probability != score {
                    break;
                }
                if keys[row as usize] != keys[best as usize] && is_eligible(row) {
                    if distinct < 0 || row < distinct {
                        distinct = row;
                    }
                    score = probability;
                }
            }
        }
        let margin = if runner >= 0 {
            probabilities[best as usize] - probabilities[runner as usize]
        } else {
            f64::NAN
        };
        decisions.extend([
            best,
            runner,
            distinct,
            status as i64,
            required_count,
            excluded_count,
        ]);
        margins.push(margin);
    }

    Ranking {
        all: GroupRows {
            offsets,
            rows,
            ranked,
        },
        eligible: eligible.filter(|filtered| filtered.rows.len() != queries.len()),
        decisions,
        margins,
    }
}

type PyRanking<'py> = (
    PyGroupRows<'py>,
    Option<PyGroupRows<'py>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray1<f64>>,
);

fn mask_slice<'a>(values: &'a Option<PyReadonlyArray1<'_, bool>>) -> PyResult<Option<&'a [bool]>> {
    Ok(values
        .as_ref()
        .map(PyReadonlyArray1::as_slice)
        .transpose()?)
}

/// Return full and eligible rows in first-seen query order, plus each query's decision state.
#[pyfunction]
#[pyo3(signature = (queries, probabilities, ranks=None, keys=None, *, required=None, orcid=None, vetoed=None, name_conflict=None, excluded=None))]
#[allow(clippy::too_many_arguments)]
fn rank_linker_candidates<'py>(
    py: Python<'py>,
    queries: PyReadonlyArray1<'py, i64>,
    probabilities: PyReadonlyArray1<'py, f64>,
    ranks: Option<PyReadonlyArray1<'py, i64>>,
    keys: Option<Vec<String>>,
    required: Option<PyReadonlyArray1<'py, bool>>,
    orcid: Option<PyReadonlyArray1<'py, bool>>,
    vetoed: Option<PyReadonlyArray1<'py, bool>>,
    name_conflict: Option<PyReadonlyArray1<'py, bool>>,
    excluded: Option<PyReadonlyArray1<'py, bool>>,
) -> PyResult<PyRanking<'py>> {
    let queries = queries.as_slice()?;
    let probabilities = probabilities.as_slice()?;
    let ranks = ranks.as_ref().map(PyReadonlyArray1::as_slice).transpose()?;
    let masks = Masks {
        required: mask_slice(&required)?,
        orcid: mask_slice(&orcid)?,
        vetoed: mask_slice(&vetoed)?,
        name_conflict: mask_slice(&name_conflict)?,
        excluded: mask_slice(&excluded)?,
    };
    let lengths = [
        Some(probabilities.len()),
        ranks.map(<[i64]>::len),
        keys.as_ref().map(Vec::len),
        masks.required.map(<[bool]>::len),
        masks.orcid.map(<[bool]>::len),
        masks.vetoed.map(<[bool]>::len),
        masks.name_conflict.map(<[bool]>::len),
        masks.excluded.map(<[bool]>::len),
    ];
    if lengths
        .into_iter()
        .flatten()
        .any(|len| len != queries.len())
    {
        return Err(PyValueError::new_err(
            "linker candidate arrays must have the same length",
        ));
    }

    let result = rank_candidates(queries, probabilities, ranks, keys.as_deref(), masks);
    let decisions =
        numpy::ndarray::Array2::from_shape_vec((result.margins.len(), 6), result.decisions)
            .expect("six decision values per query");
    Ok((
        result.all.into_arrays(py),
        result.eligible.map(|rows| rows.into_arrays(py)),
        decisions.into_pyarray(py),
        result.margins.into_pyarray(py),
    ))
}

/// Sum the f64 feature products left to right in index order, then add each bias.
/// Keep multiplication and addition separate to preserve rounding without FMA.
/// Subtract the row maximum, exponentiate, then sum in class order and normalize.
/// Link only when its expected cost is strictly lower than the cost of abstaining.
#[pyfunction]
fn score_logistic_gate<'py>(
    py: Python<'py>,
    features: PyReadonlyArray2<'py, f64>,
    weights: PyReadonlyArray2<'py, f64>,
    bias: [f64; 3],
    costs: [f64; 3],
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<bool>>)> {
    let features = features.as_array();
    let weights = weights.as_array();
    if weights.dim() != (features.ncols(), 3) {
        return Err(PyValueError::new_err(
            "logistic gate weights must have three classes and match feature width",
        ));
    }
    let mut probabilities = Vec::with_capacity(features.nrows() * 3);
    let mut links = Vec::with_capacity(features.nrows());
    let [false_abstain, false_link, wrong] = costs;
    for row in features.rows() {
        let mut logits = [0.0_f64; 3];
        for (feature, weight) in row.iter().zip(weights.rows()) {
            for k in 0..3 {
                logits[k] += feature * weight[k];
            }
        }
        for k in 0..3 {
            logits[k] += bias[k];
        }
        let peak = logits[0].max(logits[1]).max(logits[2]);
        let exp = logits.map(|logit| (logit - peak).exp());
        let total = (exp[0] + exp[1]) + exp[2];
        let [p0, p1, p2] = exp.map(|value| value / total);
        probabilities.extend([p0, p1, p2]);
        links.push(false_link * p0 + wrong * p1 < false_abstain * (p1 + p2));
    }
    let probabilities =
        numpy::ndarray::Array2::from_shape_vec((features.nrows(), 3), probabilities)
            .expect("three probabilities per gate row");
    Ok((probabilities.into_pyarray(py), links.into_pyarray(py)))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rank_linker_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(score_logistic_gate, m)?)
}
