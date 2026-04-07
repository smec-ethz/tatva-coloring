mod coloring;

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyModule;

/// Color a sparse matrix's distance-2 graph and emit colors and seed vectors.
#[pyfunction]
fn distance2_color_and_seeds(
    py: Python<'_>,
    row_ptr: PyReadonlyArray1<'_, i64>,
    col_idx: PyReadonlyArray1<'_, i64>,
    n_dofs: usize,
) -> PyResult<(Py<PyArray1<i32>>, Vec<Py<PyArray1<bool>>>)> {
    coloring::distance2_color_and_seeds_impl(py, row_ptr, col_idx, n_dofs)
}

/// Compute distance-2 colors for a CSR sparse matrix.
#[pyfunction]
fn distance2_colors(
    py: Python<'_>,
    row_ptr: PyReadonlyArray1<'_, i64>,
    col_idx: PyReadonlyArray1<'_, i64>,
    n_dofs: usize,
) -> PyResult<Py<PyArray1<i32>>> {
    coloring::distance2_colors_py_impl(py, row_ptr, col_idx, n_dofs)
}

/// Python module definition.
#[pymodule]
fn _tatva_coloring(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(distance2_color_and_seeds, m)?)?;
    m.add_function(wrap_pyfunction!(distance2_colors, m)?)?;
    Ok(())
}
