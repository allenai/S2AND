//! Flat clusters from a linkage tree, numbered as SciPy's `fcluster(criterion="distance")` numbers them,
//! and the Euclidean distances that SciPy's `pdist` computes.
//!
//! The cut ports SciPy's `is_valid_linkage` and `cluster_dist`, so invalid trees raise and
//! cluster numbers, and the cluster ids built from them, stay unchanged.

use numpy::ndarray::ArrayView2;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Reject trees SciPy's `is_valid_linkage` rejects, with its messages and in its order.
///
/// SciPy checks nothing more for a tree with one merge.
fn check_like_scipy(tree: ArrayView2<'_, f64>) -> Result<(), String> {
    let merges = tree.nrows();
    if merges < 2 {
        return Ok(());
    }
    let column_any =
        |column: usize, bad: &dyn Fn(f64) -> bool| (0..merges).any(|row| bad(tree[[row, column]]));
    if (0..2).any(|column| column_any(column, &|value| value < 0.0)) {
        return Err("Linkage contains negative indices.".to_string());
    }
    if column_any(2, &|value| value < 0.0) {
        return Err("Linkage contains negative distances.".to_string());
    }
    if column_any(3, &|value| value < 0.0) {
        return Err("Linkage contains negative counts.".to_string());
    }
    if column_any(3, &|value| value > (merges + 1) as f64) {
        return Err("Linkage contains excessive observations in a cluster".to_string());
    }
    if (0..merges).any(|row| tree[[row, 0]].max(tree[[row, 1]]) >= (merges + 1 + row) as f64) {
        return Err("Linkage uses non-singleton cluster before it is formed.".to_string());
    }
    let mut children: Vec<f64> = (0..merges)
        .flat_map(|row| [tree[[row, 0]], tree[[row, 1]]])
        .collect();
    children.sort_by(f64::total_cmp);
    children.dedup();
    if children.len() < 2 * merges {
        return Err("Linkage uses the same cluster more than once.".to_string());
    }
    Ok(())
}

/// Read each merge's two child node ids and reject ids no earlier node defines.
fn merge_children(tree: ArrayView2<'_, f64>) -> Result<Vec<(usize, usize)>, String> {
    let observations = tree.nrows() + 1;
    let mut children = Vec::with_capacity(tree.nrows());
    for row in 0..tree.nrows() {
        let mut pair = [0usize; 2];
        for (column, child) in pair.iter_mut().enumerate() {
            let value = tree[[row, column]];
            // A child is an observation or an earlier merge, so its id is below the observations plus this row.
            if !(value >= 0.0 && value.fract() == 0.0 && value < (observations + row) as f64) {
                return Err(format!(
                    "Linkage row {row} names an invalid child node {value}"
                ));
            }
            *child = value as usize;
        }
        if pair[0] == pair[1] {
            return Err(format!(
                "Linkage row {row} merges node {} with itself.",
                pair[0]
            ));
        }
        children.push((pair[0], pair[1]));
    }
    Ok(children)
}

/// Validate a linkage tree like SciPy and precompute each merge's children and monotone subtree height.
fn prepare_tree(
    tree: ArrayView2<'_, f64>,
) -> Result<(usize, Vec<(usize, usize)>, Vec<f64>), String> {
    if tree.ncols() != 4 {
        return Err("Linkage matrix must have 4 columns.".to_string());
    }
    if tree.nrows() == 0 {
        return Err("Linkage must be computed on at least two observations.".to_string());
    }
    check_like_scipy(tree)?;
    let observations = tree.nrows() + 1;
    let children = merge_children(tree)?;

    // Children precede their parent, so one forward pass finds each subtree's highest merge.
    // Compare in SciPy's order so a NaN height propagates the same way.
    let mut highest = vec![0.0_f64; tree.nrows()];
    for (row, &(left, right)) in children.iter().enumerate() {
        let mut height = tree[[row, 2]];
        for child in [left, right] {
            if child >= observations && highest[child - observations] > height {
                height = highest[child - observations];
            }
        }
        highest[row] = height;
    }
    Ok((observations, children, highest))
}

/// Walk a validated linkage tree depth first, numbering flat clusters at `cutoff` as SciPy does.
fn cut_prepared(
    observations: usize,
    children: &[(usize, usize)],
    highest: &[f64],
    cutoff: f64,
) -> (Vec<i32>, i32) {
    let mut labels = vec![0_i32; observations];
    let mut visited = vec![false; 2 * observations - 1];
    let mut stack = vec![2 * observations - 2];
    let mut cluster_count = 0_i32;
    let mut leader: Option<usize> = None;
    while let Some(&node) = stack.last() {
        let row = node - observations;
        let (left, right) = children[row];
        if leader.is_none() && highest[row] <= cutoff {
            leader = Some(row);
            cluster_count += 1;
        }
        if left >= observations && !visited[left] {
            visited[left] = true;
            stack.push(left);
            continue;
        }
        if right >= observations && !visited[right] {
            visited[right] = true;
            stack.push(right);
            continue;
        }
        for child in [left, right] {
            if child < observations {
                // An observation outside every cluster forms its own.
                if leader.is_none() {
                    cluster_count += 1;
                }
                labels[child] = cluster_count;
            }
        }
        if leader == Some(row) {
            leader = None;
        }
        stack.pop();
    }
    (labels, cluster_count)
}

/// Return one flat cluster number per observation, starting at 1.
///
/// A cluster is a largest subtree whose highest merge is at most `cutoff`.
fn cut_at_distance(tree: ArrayView2<'_, f64>, cutoff: f64) -> Result<Vec<i32>, String> {
    let (observations, children, highest) = prepare_tree(tree)?;
    let (labels, _) = cut_prepared(observations, &children, &highest, cutoff);
    Ok(labels)
}

/// Cut a linkage tree at `cutoff`, splitting clusters that hold at least two pieces of size
/// `>= large_merge_min_size` at `large_merge_cutoff` (`LMC_piece`).
///
/// Inside any `cutoff` cluster that splits, every `large_merge_cutoff` piece with at least
/// `large_merge_min_size` observations forms its own cluster, and smaller pieces attach to
/// the largest piece of that `cutoff` cluster (ties broken by earliest SciPy walk order).
/// When no cluster splits, cluster numbers match `cut_at_distance(tree, cutoff)` exactly.
fn cut_with_large_merge(
    tree: ArrayView2<'_, f64>,
    cutoff: f64,
    large_merge_cutoff: f64,
    large_merge_min_size: usize,
) -> Result<Vec<i32>, String> {
    if !large_merge_cutoff.is_finite() || large_merge_cutoff < 0.0 {
        return Err("large_merge_eps must be finite and non-negative.".to_string());
    }
    if large_merge_min_size < 2 {
        return Err("large_merge_min_size must be at least 2.".to_string());
    }
    let (observations, children, highest) = prepare_tree(tree)?;
    let (lab_hi, k_hi) = cut_prepared(observations, &children, &highest, cutoff);
    if !(large_merge_cutoff < cutoff) {
        return Ok(lab_hi);
    }

    let k_hi_usize = k_hi as usize;
    let mut hi_counts = vec![0usize; k_hi_usize];
    for &label in &lab_hi {
        hi_counts[(label - 1) as usize] += 1;
    }
    let split_threshold = large_merge_min_size.saturating_mul(2);
    if !hi_counts.iter().any(|&count| count >= split_threshold) {
        return Ok(lab_hi);
    }

    let (lab_lo, _) = cut_prepared(observations, &children, &highest, large_merge_cutoff);

    // Group observation indices by their `cutoff` cluster in O(n) via CSR offsets.
    let mut offsets = vec![0usize; k_hi_usize + 1];
    for i in 0..k_hi_usize {
        offsets[i + 1] = offsets[i] + hi_counts[i];
    }
    let mut cursor = offsets[..k_hi_usize].to_vec();
    let mut grouped = vec![0usize; observations];
    for (obs, &label) in lab_hi.iter().enumerate() {
        let c = (label - 1) as usize;
        grouped[cursor[c]] = obs;
        cursor[c] += 1;
    }

    let mut out = vec![0_i32; observations];
    let mut next_cluster = 0_i32;
    let mut pairs: Vec<(i32, usize)> = Vec::new();
    let mut pieces: Vec<(i32, usize, usize)> = Vec::new();

    for c in 0..k_hi_usize {
        let members = &grouped[offsets[c]..offsets[c + 1]];
        if members.len() < split_threshold {
            next_cluster += 1;
            for &obs in members {
                out[obs] = next_cluster;
            }
            continue;
        }

        pairs.clear();
        pairs.extend(members.iter().map(|&obs| (lab_lo[obs], obs)));
        pairs.sort_unstable_by_key(|&(lo, _)| lo);

        pieces.clear();
        let mut start = 0usize;
        let mut big_count = 0usize;
        while start < pairs.len() {
            let lo = pairs[start].0;
            let mut end = start + 1;
            while end < pairs.len() && pairs[end].0 == lo {
                end += 1;
            }
            let size = end - start;
            if size >= large_merge_min_size {
                big_count += 1;
            }
            pieces.push((lo, start, end));
            start = end;
        }

        if big_count <= 1 {
            next_cluster += 1;
            for &obs in members {
                out[obs] = next_cluster;
            }
            continue;
        }

        // Pieces are sorted by ascending `lo` label, so the first max-size piece breaks ties
        // by earliest SciPy walk order (matching `np.argmax` over sorted `(hi, lo)` pairs).
        let mut home_idx = 0usize;
        let mut home_size = 0usize;
        for (idx, &(_, s, e)) in pieces.iter().enumerate() {
            let size = e - s;
            if size > home_size {
                home_size = size;
                home_idx = idx;
            }
        }

        let mut piece_id = vec![0_i32; pieces.len()];
        for (idx, &(_, s, e)) in pieces.iter().enumerate() {
            if e - s >= large_merge_min_size {
                next_cluster += 1;
                piece_id[idx] = next_cluster;
            }
        }
        let home_cluster = piece_id[home_idx];
        for (idx, &(_, s, e)) in pieces.iter().enumerate() {
            let target = if e - s >= large_merge_min_size {
                piece_id[idx]
            } else {
                home_cluster
            };
            for &(_, obs) in &pairs[s..e] {
                out[obs] = target;
            }
        }
    }

    Ok(out)
}

/// Return condensed Euclidean distances between the rows of a row-major matrix.
///
/// Squares are summed one feature at a time, as SciPy's `pdist` sums them on x86-64.
/// Rust never fuses a multiply and an add, so every platform gets the same values.
fn euclidean_rows(data: &[f64], rows: usize, features: usize) -> Vec<f64> {
    let mut distances = Vec::with_capacity(rows * rows.saturating_sub(1) / 2);
    for i in 0..rows {
        let left = &data[i * features..(i + 1) * features];
        for j in i + 1..rows {
            let right = &data[j * features..(j + 1) * features];
            let mut sum = 0.0_f64;
            for (a, b) in left.iter().zip(right) {
                let difference = a - b;
                sum += difference * difference;
            }
            distances.push(sum.sqrt());
        }
    }
    distances
}

/// Cut a linkage tree at `cutoff` and return SciPy `fcluster` cluster numbers as int32.
#[pyfunction]
pub(crate) fn cut_linkage_at_distance<'py>(
    py: Python<'py>,
    linkage: PyReadonlyArray2<'py, f64>,
    cutoff: f64,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let labels = cut_at_distance(linkage.as_array(), cutoff).map_err(PyValueError::new_err)?;
    Ok(labels.into_pyarray(py))
}

/// Cut a linkage tree at `cutoff` with the Large-Merge Cut (`LMC_piece`) rule as int32.
#[pyfunction]
pub(crate) fn cut_linkage_with_large_merge<'py>(
    py: Python<'py>,
    linkage: PyReadonlyArray2<'py, f64>,
    cutoff: f64,
    large_merge_cutoff: f64,
    large_merge_min_size: usize,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let labels = cut_with_large_merge(
        linkage.as_array(),
        cutoff,
        large_merge_cutoff,
        large_merge_min_size,
    )
    .map_err(PyValueError::new_err)?;
    Ok(labels.into_pyarray(py))
}

/// Return the condensed Euclidean distances between the rows of a C-contiguous float64 matrix.
#[pyfunction]
pub(crate) fn euclidean_condensed_distances<'py>(
    py: Python<'py>,
    observations: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let view = observations.as_array();
    let (rows, features) = (view.nrows(), view.ncols());
    let data = observations.as_slice()?;
    let distances = py.allow_threads(|| euclidean_rows(data, rows, features));
    Ok(distances.into_pyarray(py))
}

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::ndarray::array;

    #[test]
    fn numbers_clusters_in_scipy_walk_order() {
        // Observations 0..4; node 4 = (0, 3) at 0.1, node 5 = (1, 2) at 0.2, root 6 = (4, 5) at 0.9.
        let tree = array![
            [0.0, 3.0, 0.1, 2.0],
            [1.0, 2.0, 0.2, 2.0],
            [4.0, 5.0, 0.9, 4.0]
        ];
        assert_eq!(cut_at_distance(tree.view(), 0.5).unwrap(), vec![1, 2, 2, 1]);
        assert_eq!(
            cut_at_distance(tree.view(), 0.15).unwrap(),
            vec![1, 2, 3, 1]
        );
        assert_eq!(cut_at_distance(tree.view(), 1.0).unwrap(), vec![1, 1, 1, 1]);
    }

    #[test]
    fn rejects_trees_scipy_rejects() {
        let child_reused = array![[0.0, 1.0, 0.1, 2.0], [0.0, 3.0, 0.5, 3.0]];
        let negative_height = array![[0.0, 1.0, -0.1, 2.0], [2.0, 3.0, 0.5, 3.0]];
        let child_defined_later = array![[0.0, 3.0, 0.1, 2.0], [1.0, 2.0, 0.2, 2.0]];
        for tree in [child_reused, negative_height, child_defined_later] {
            assert!(cut_at_distance(tree.view(), 0.5).is_err());
        }
    }

    #[test]
    fn sums_squares_feature_by_feature() {
        let data = [0.0, 0.0, 3.0, 4.0, 6.0, 8.0];
        assert_eq!(euclidean_rows(&data, 3, 2), vec![5.0, 10.0, 5.0]);
    }

    #[test]
    fn large_merge_cut_splits_two_large_pieces_and_attaches_small_piece_to_largest() {
        // 6 observations:
        //   piece A = {0, 1, 2} merged at 0.10 (size 3)
        //   piece B = {3, 4}    merged at 0.12 (size 2)
        //   singleton {5}       merged with B at 0.35 (size 3), then with A at 0.36 (size 6)
        // At cutoff=0.38, all 6 are one cluster; at low=0.32 with min_size=2, A (3) and B (2)
        // are both large pieces, while {5} (size 1) attaches to A (the largest piece).
        let tree = array![
            [0.0, 1.0, 0.10, 2.0],
            [6.0, 2.0, 0.10, 3.0],
            [3.0, 4.0, 0.12, 2.0],
            [8.0, 5.0, 0.35, 3.0],
            [7.0, 9.0, 0.36, 6.0]
        ];
        let labels = cut_with_large_merge(tree.view(), 0.38, 0.32, 2).unwrap();
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[0], labels[2]);
        assert_eq!(labels[3], labels[4]);
        assert_ne!(labels[0], labels[3]);
        // Singleton 5 attaches to the largest piece (A), even though it merged with B first.
        assert_eq!(labels[5], labels[0]);
        // With min_size=3, only piece A reaches min_size, so the cluster does not split.
        assert_eq!(
            cut_with_large_merge(tree.view(), 0.38, 0.32, 3).unwrap(),
            vec![1, 1, 1, 1, 1, 1]
        );
        // When large_merge_cutoff >= cutoff, it is a no-op matching cut_at_distance.
        assert_eq!(
            cut_with_large_merge(tree.view(), 0.32, 0.32, 2).unwrap(),
            cut_at_distance(tree.view(), 0.32).unwrap()
        );
    }

    #[test]
    fn large_merge_cut_rejects_one_row_repeated_child_without_panicking() {
        let repeated = array![[0.0, 0.0, 0.1, 2.0]];
        assert!(cut_with_large_merge(repeated.view(), 0.38, 0.32, 2).is_err());
    }
}
