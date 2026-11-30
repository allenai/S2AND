//! Flat clusters from a linkage tree, numbered as SciPy's `fcluster(criterion="distance")` numbers them.
//!
//! The walk ports SciPy's `cluster_dist`, so cluster numbers, and the cluster ids built from them, stay unchanged.

use numpy::ndarray::ArrayView2;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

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
    if tree.ncols() != 4 || tree.nrows() == 0 {
        return Err("A linkage matrix needs four columns and at least one merge".to_string());
    }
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
    fn rejects_a_child_defined_later() {
        let tree = array![[0.0, 3.0, 0.1, 2.0], [1.0, 2.0, 0.2, 2.0]];
        assert!(cut_at_distance(tree.view(), 0.5).is_err());
    }
}
