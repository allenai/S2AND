use numpy::{IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadwriteArray1};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use sha2::{Digest, Sha256};
use std::io::{self, Read};

use crate::arrow_dataset::RetainedFile;
use crate::fnv64;

const READ_BUFFER_BYTES: usize = 1024 * 1024;

fn reader_sha256(mut source: impl Read) -> io::Result<String> {
    let mut sha256 = Sha256::new();
    let mut buffer = vec![0u8; READ_BUFFER_BYTES];
    loop {
        let byte_count = source.read(&mut buffer)?;
        if byte_count == 0 {
            break;
        }
        sha256.update(&buffer[..byte_count]);
    }
    Ok(format!("{:x}", sha256.finalize()))
}

#[pyfunction]
fn _arrow_retained_file_sha256(py: Python<'_>, handle: isize, label: String) -> PyResult<String> {
    let source = RetainedFile::from_raw_handle(handle, label)?;
    py.allow_threads(|| reader_sha256(source.reader()))
        .map_err(|error| {
            crate::raw_arrow::arrow_io::io_error_to_py(
                "failed to hash retained Arrow file",
                source.label(),
                error,
            )
        })
}

#[pyfunction]
fn fnv64_utf8_batch(py: Python<'_>, values: Vec<String>) -> Vec<u64> {
    py.allow_threads(move || values.iter().map(|value| fnv64(value.as_bytes())).collect())
}

/// Hash each value of an Arrow UTF-8 array with FNV-1a 64, given its offsets and data buffers.
///
/// The lookup-index writer hashes every key of a table; reading the Arrow buffers
/// directly avoids one Python string per key.
#[pyfunction]
fn fnv64_utf8_offsets<'py>(
    py: Python<'py>,
    offsets: PyReadonlyArray1<'py, i64>,
    data: PyReadonlyArray1<'py, u8>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let offsets = offsets.as_slice()?;
    let data = data.as_slice()?;
    if offsets
        .windows(2)
        .any(|pair| pair[0] < 0 || pair[1] < pair[0] || pair[1] as usize > data.len())
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Arrow string offsets must be nondecreasing and within the data buffer",
        ));
    }
    let hashes: Vec<u64> = py.allow_threads(|| {
        offsets
            .windows(2)
            .map(|pair| fnv64(&data[pair[0] as usize..pair[1] as usize]))
            .collect()
    });
    Ok(hashes.into_pyarray(py))
}

/// Sort lookup-index records by key hash, then batch index, in place.
///
/// The two arrays are the columns of one record list and stay paired.
#[pyfunction]
fn sort_key_hash_batch_records(
    py: Python<'_>,
    mut key_hashes: PyReadwriteArray1<'_, u64>,
    mut batch_indices: PyReadwriteArray1<'_, u32>,
) -> PyResult<()> {
    let key_hashes = key_hashes.as_slice_mut()?;
    let batch_indices = batch_indices.as_slice_mut()?;
    if key_hashes.len() != batch_indices.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "key_hashes and batch_indices differ in length: {} != {}",
            key_hashes.len(),
            batch_indices.len()
        )));
    }
    py.allow_threads(|| {
        let mut records: Vec<(u64, u32)> = key_hashes
            .iter()
            .copied()
            .zip(batch_indices.iter().copied())
            .collect();
        // Equal records have equal bytes, so an unstable sort writes the same index.
        records.sort_unstable();
        for (position, (key_hash, batch_index)) in records.into_iter().enumerate() {
            key_hashes[position] = key_hash;
            batch_indices[position] = batch_index;
        }
    });
    Ok(())
}

pub(crate) fn add_to_module(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_arrow_retained_file_sha256, module)?)?;
    module.add_function(wrap_pyfunction!(fnv64_utf8_batch, module)?)?;
    module.add_function(wrap_pyfunction!(fnv64_utf8_offsets, module)?)?;
    module.add_function(wrap_pyfunction!(sort_key_hash_batch_records, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_hash_matches_fnv1a64_contract() {
        assert_eq!(fnv64(b"abc"), 16654208175385433931);
    }
}
