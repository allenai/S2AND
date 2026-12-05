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
        children.push((pair[0], pair[1]));
    }
    Ok(children)
}

/// Return one flat cluster number per observation, starting at 1.
///
/// A cluster is a largest subtree whose highest merge is at most `cutoff`.
fn cut_at_distance(tree: ArrayView2<'_, f64>, cutoff: f64) -> Result<Vec<i32>, String> {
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

    // Walk depth first from the root, left child first, numbering clusters as SciPy does.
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
    Ok(labels)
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
}
