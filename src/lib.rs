mod coloring;
mod tracer;

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};

use crate::tracer::accumulator::CouplingAccumulator;
use crate::tracer::env::Environment;
use crate::tracer::interpreter::execute_jaxpr;
use crate::tracer::jaxpr::Jaxpr;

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

/// Helper function to test parsing JAXPR JSON strings.
#[pyfunction]
pub fn parse_and_print_jaxpr(json_str: &str) -> PyResult<()> {
    let jaxpr: Jaxpr = serde_json::from_str(json_str)
        .map_err(|err| PyValueError::new_err(format!("Failed to parse JAXPR JSON: {err}")))?;

    println!(
        "Parsed JAXPR with {} variables and {} equations.",
        jaxpr.num_total_vars,
        jaxpr.eqns.len()
    );
    Ok(())
}

/// Traces a serialized JAXPR computational graph to compute the 2nd-order Hessian sparsity pattern.
///
/// Parameters:
/// - `json_str`: The serialized JAXPR graph as a JSON string.
/// - `full_symmetric`: If `true` (default), returns both lower and upper triangular coordinate pairs (i, j) and (j, i).
///   If `false`, returns only upper triangular pairs (i <= j).
///
/// Returns:
/// - `(rows, cols)` tuple of `u32` vectors containing the non-zero Hessian pair coordinates.
#[pyfunction]
#[pyo3(signature = (json_str, full_symmetric=true, first_n=Vec::new(), debug=false))]
pub fn trace_hessian_sparsity(
    py: Python<'_>,
    json_str: &str,
    full_symmetric: bool,
    first_n: Vec<usize>,
    debug: bool,
) -> PyResult<(Py<PyArray1<u32>>, Py<PyArray1<u32>>)> {
    // 1. Deserialize the JSON string into the Rust Jaxpr AST
    let jaxpr: Jaxpr = serde_json::from_str(json_str)
        .map_err(|err| PyValueError::new_err(format!("Failed to parse JAXPR JSON: {err}")))?;

    // 2. Build the Environment and pre-scan for reference counts (liveness analysis)
    let mut env = Environment::from_jaxpr(&jaxpr);

    // 3. Seed invars[0] (u) with singleton DOFs [0..N-1], and parameters/constants as empty
    env.init_inputs(&jaxpr);

    // 4. Initialize the global CouplingAccumulator for non-linear interaction recording
    let mut acc = CouplingAccumulator::new();

    // 5. Execute the JAXPR graph top-to-bottom
    let mut first_n = first_n; // Make mutable for consumption in execute_jaxpr
    execute_jaxpr(&jaxpr, &mut env, &mut acc, &mut first_n, debug, &[]);

    // 6. Deduplicate accumulated non-zero pairs and export coordinate vectors
    let (rows, cols) = acc.finalize(full_symmetric);

    let rows_arr = PyArray1::from_vec(py, rows).into();
    let cols_arr = PyArray1::from_vec(py, cols).into();

    Ok((rows_arr, cols_arr))
}

/// Debug function: Executes JAXPR up to `first_n` limit and exposes internal environment state and accumulator.
#[pyfunction]
#[pyo3(signature = (json_str, first_n=Vec::new(), full_symmetric=false))]
pub fn debug_trace_hessian_sparsity<'py>(
    py: Python<'py>,
    json_str: &str,
    first_n: Vec<usize>,
    full_symmetric: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let jaxpr: Jaxpr = serde_json::from_str(json_str)
        .map_err(|err| PyValueError::new_err(format!("Failed to parse JAXPR JSON: {err}")))?;

    let mut env = Environment::from_jaxpr(&jaxpr);
    env.init_inputs(&jaxpr);

    let mut acc = CouplingAccumulator::new();
    let mut first_n = first_n;

    execute_jaxpr(&jaxpr, &mut env, &mut acc, &mut first_n, false, &[]);

    let out_dict = PyDict::new(py);

    // 1. Export variables in Environment
    let vars_dict = PyDict::new(py);
    for var_id in 0..env.nodes.len() {
        if let Some(tensor) = &env.nodes[var_id] {
            let var_info = PyDict::new(py);
            var_info.set_item("shape", &tensor.shape)?;
            var_info.set_item("ndim", tensor.ndim())?;
            var_info.set_item("len", tensor.len())?;

            let elements_d1: Vec<Vec<u32>> = tensor
                .elements
                .iter()
                .map(|node| node.d1.to_vec())
                .collect();
            var_info.set_item("d1", elements_d1)?;

            vars_dict.set_item(var_id, var_info)?;
        }
    }
    out_dict.set_item("vars", vars_dict)?;

    // 2. Export accumulator state
    let acc_info = PyDict::new(py);
    acc_info.set_item("raw_pairs_count", acc.len())?;

    let (rows, cols) = acc.finalize(full_symmetric);
    let rows_arr = PyArray1::from_vec(py, rows);
    let cols_arr = PyArray1::from_vec(py, cols);
    acc_info.set_item("rows", rows_arr)?;
    acc_info.set_item("cols", cols_arr)?;

    out_dict.set_item("accumulator", acc_info)?;

    Ok(out_dict)
}

/// Python module definition.
#[pymodule]
fn _tatva_coloring(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(distance2_color_and_seeds, m)?)?;
    m.add_function(wrap_pyfunction!(distance2_colors, m)?)?;
    m.add_function(wrap_pyfunction!(parse_and_print_jaxpr, m)?)?;
    m.add_function(wrap_pyfunction!(trace_hessian_sparsity, m)?)?;
    m.add_function(wrap_pyfunction!(debug_trace_hessian_sparsity, m)?)?;
    Ok(())
}
