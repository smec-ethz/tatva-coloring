use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Private bridge: acquire owned buffers before releasing the GIL.
#[pyfunction]
pub fn _prepare_symmetric_coloring(
    py: Python<'_>,
    row_ptr: PyReadonlyArray1<'_, i64>,
    col_idx: PyReadonlyArray1<'_, i64>,
    n_dofs: usize,
    method: String,
    orderings: Vec<String>,
    postprocessing: bool,
) -> PyResult<Py<PyDict>> {
    let ptr: Vec<_> = row_ptr.as_array().iter().copied().collect();
    let col: Vec<_> = col_idx.as_array().iter().copied().collect();
    let plan = py
        .detach(move || {
            crate::symmetric::prepare(&ptr, &col, n_dofs, &method, &orderings, postprocessing)
        })
        .map_err(PyValueError::new_err)?;
    let out = PyDict::new(py);
    macro_rules! array {
        ($($field:ident),* $(,)?) => { $(out.set_item(stringify!($field), PyArray1::from_vec(py, plan.$field))?;)* };
    }
    array!(
        colors,
        row_ptr,
        col_idx,
        group_ptr,
        group_dofs,
        direct_positions,
        source_rows,
        source_colors,
        edge_positions,
        edge_mirrors,
        read_rows,
        read_colors,
        update_rows,
        update_colors,
        level_ptr
    );
    out.set_item("algorithm", plan.algorithm)?;
    out.set_item("ordering", plan.ordering)?;
    out.set_item("recovery_method", plan.recovery_method)?;
    out.set_item("preparation_seconds", plan.preparation_seconds)?;
    let stats: Vec<_> = plan
        .stats
        .into_iter()
        .map(|s| {
            (
                s.algorithm,
                s.ordering,
                s.recovery_method,
                s.before,
                s.after,
                s.ordering_seconds,
                s.coloring_seconds,
            )
        })
        .collect();
    out.set_item("candidate_stats", stats)?;
    Ok(out.unbind())
}
