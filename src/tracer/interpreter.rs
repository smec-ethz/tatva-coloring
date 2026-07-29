use smallvec::{SmallVec, smallvec};

use crate::tracer::accumulator::CouplingAccumulator;
use crate::tracer::env::Environment;
use crate::tracer::jaxpr::{Jaxpr, JaxprEqn, VarShapes};
use crate::tracer::primitives::contractions::{
    eval_dense_linalg, eval_dot_general, eval_reduce_sum, eval_reduce_zero_dep,
};
use crate::tracer::primitives::elementwise::{
    eval_binary_nonlinear_general, eval_div, eval_integer_pow, eval_linear_binary, eval_mul,
    eval_pow, eval_select_n, eval_unary_nonlinear, eval_zero_dep_binary,
};
use crate::tracer::primitives::layout::{
    eval_broadcast_in_dim, eval_concatenate, eval_dynamic_slice, eval_dynamic_update_slice,
    eval_gather, eval_iota, eval_pad, eval_reshape, eval_rev, eval_scatter, eval_slice,
    eval_squeeze, eval_stack, eval_transpose,
};
use crate::tracer::primitives::subgraph::{eval_scan, eval_subgraph};
use crate::tracer::tensor::TensorNode;

/// Stack-allocated output container for equation evaluations.
/// Fits 1 TensorNode inline on the stack with zero heap allocation.
pub type OutTensors = SmallVec<[TensorNode; 1]>;

/// Main entry point: Executes a JAXPR computational graph top-to-bottom.
pub fn execute_jaxpr(
    jaxpr: &Jaxpr,
    env: &mut Environment,
    acc: &mut CouplingAccumulator,
    first_n: &mut Vec<usize>,
    debug: bool,
    path: &[usize],
) -> bool {
    let limit = if first_n.is_empty() {
        None
    } else {
        Some(first_n.remove(0))
    };

    for (_i, eqn) in jaxpr.eqns.iter().enumerate() {
        let is_last = limit.is_some_and(|n| _i == n);
        let mut current_path = path.to_vec();
        current_path.push(_i);

        let mut empty_vec: Vec<usize> = Vec::new();
        let stop = eval_equation(
            eqn,
            env,
            acc,
            &jaxpr.var_shapes,
            if is_last { first_n } else { &mut empty_vec },
            debug,
            &current_path,
        );

        if stop {
            return true;
        }
        if is_last {
            return true;
        }
    }
    false
}

use crate::tracer::concrete::try_concrete_eval;

fn prim_introduces_nonlinearity(
    primitive: &str,
    in_tensors: &[TensorNode],
    params: &serde_json::Value,
) -> bool {
    let active_count = in_tensors
        .iter()
        .filter(|t| t.elements.iter().any(|n| !n.d1.is_empty()))
        .count();
    let first_active = in_tensors
        .first()
        .map_or(false, |t| t.elements.iter().any(|n| !n.d1.is_empty()));
    let second_active = in_tensors
        .get(1)
        .map_or(false, |t| t.elements.iter().any(|n| !n.d1.is_empty()));

    match primitive {
        "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "exp" | "exp2" | "expm1" | "log"
        | "log1p" | "log2" | "sqrt" | "rsqrt" | "cbrt" | "tanh" | "sinh" | "cosh" | "atanh"
        | "asinh" | "acosh" | "erf" | "erfc" | "erfinv" | "lgamma" | "digamma" | "logistic" => {
            first_active
        }
        "integer_pow" => {
            let y = params.get("y").and_then(|v| v.as_i64()).unwrap_or(1);
            (y >= 2 || y <= -1) && first_active
        }
        "mul" | "scatter-mul" | "dot_general" => active_count >= 2,
        "div" => second_active,
        "pow" | "rem" | "atan2" | "igamma" | "igammac" | "nextafter" | "complex" => {
            active_count > 0
        }
        "lu"
        | "custom_linear_solve"
        | "triangular_solve"
        | "lu_solve"
        | "cholesky"
        | "eig"
        | "eigh"
        | "custom_vjp_call"
        | "custom_jvp_call"
        | "pure_callback"
        | "io_callback"
        | "ffi_call" => active_count > 0,
        _ => false,
    }
}

/// Evaluates a single JAXPR equation by dispatching to specialized primitive modules.
fn eval_equation(
    eqn: &JaxprEqn,
    env: &mut Environment,
    acc: &mut CouplingAccumulator,
    var_shapes: &VarShapes,
    first_n: &mut Vec<usize>,
    debug: bool,
    path: &[usize],
) -> bool {
    // 1. Resolve input atoms into owned TensorNodes & concrete values
    let in_tensors: Vec<TensorNode> = eqn
        .invars
        .iter()
        .map(|atom| env.resolve_atom(atom))
        .collect();

    let in_vals: Vec<Option<ndarray::ArrayD<f64>>> = eqn
        .invars
        .iter()
        .map(|atom| env.resolve_atom_val(atom))
        .collect();

    let concrete_out = try_concrete_eval(eqn.primitive.as_str(), &in_vals, &eqn.params);

    // Track non-linearity
    let any_in_nonlinear = eqn.invars.iter().any(|atom| env.is_atom_nonlinear(atom));
    let prim_nonlinear =
        prim_introduces_nonlinearity(eqn.primitive.as_str(), &in_tensors, &eqn.params);
    let out_is_nonlinear = any_in_nonlinear || prim_nonlinear;

    if out_is_nonlinear {
        for &ov in &eqn.outvars {
            env.mark_nonlinear(ov);
        }
    }

    // 2. Dispatch primitive logic
    let out_tensors: OutTensors = match eqn.primitive.as_str() {
        // --- LINEAR & ZERO-DEPENDENCY ELEMENTWISE ---
        "add" | "add_any" | "sub" | "max" | "min" | "complex" => {
            smallvec![eval_linear_binary(&in_tensors[0], &in_tensors[1])]
        }
        "eq"
        | "ne"
        | "lt"
        | "le"
        | "gt"
        | "ge"
        | "and"
        | "or"
        | "xor"
        | "shift_left"
        | "shift_right_arithmetic" => {
            smallvec![eval_zero_dep_binary(&in_tensors[0], &in_tensors[1])]
        }
        "not" | "floor" | "ceil" | "round" | "sign" | "is_finite" | "is_nan" | "argmax"
        | "argmin" => {
            let oshp = if !in_tensors.is_empty() {
                in_tensors[0].shape.clone()
            } else {
                Vec::new()
            };
            smallvec![TensorNode::empty(oshp)]
        }
        "select_n" => smallvec![eval_select_n(&in_tensors)],
        "neg"
        | "convert_element_type"
        | "copy"
        | "stop_gradient"
        | "real"
        | "imag"
        | "conj"
        | "device_put"
        | "debug_print"
        | "debug_callback"
        | "pure_callback"
        | "io_callback"
        | "ffi_call" => {
            if in_tensors.is_empty() {
                smallvec![TensorNode::scalar_empty()]
            } else {
                smallvec![in_tensors[0].clone()]
            }
        }

        // --- NON-LINEAR BINARY ---
        "mul" => {
            smallvec![eval_mul(&in_tensors[0], &in_tensors[1], acc)]
        }
        "div" => {
            smallvec![eval_div(&in_tensors[0], &in_tensors[1], acc)]
        }
        "pow" => {
            smallvec![eval_pow(&in_tensors[0], &in_tensors[1], acc)]
        }
        "atan2" | "rem" | "igamma" | "igammac" | "nextafter" => {
            smallvec![eval_binary_nonlinear_general(
                &in_tensors[0],
                &in_tensors[1],
                acc,
            )]
        }

        // --- NON-LINEAR UNARY ---
        "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "exp" | "exp2" | "expm1" | "log"
        | "log1p" | "log2" | "sqrt" | "rsqrt" | "cbrt" | "tanh" | "sinh" | "cosh" | "atanh"
        | "asinh" | "acosh" | "erf" | "erfc" | "logistic" | "abs" | "digamma" | "erfinv"
        | "lgamma" => {
            smallvec![eval_unary_nonlinear(&in_tensors[0], acc)]
        }
        "integer_pow" => {
            let y = eqn.params.get("y").and_then(|v| v.as_i64()).unwrap_or(1);
            smallvec![eval_integer_pow(&in_tensors[0], y, acc)]
        }

        // --- DENSE LINEAR ALGEBRA OPERATORS ---
        "lu"
        | "custom_linear_solve"
        | "triangular_solve"
        | "lu_solve"
        | "cholesky"
        | "eig"
        | "eigh"
        | "qr"
        | "svd" => eval_dense_linalg(&in_tensors, &eqn.outvars, var_shapes, acc),

        // --- LAYOUT & SPATIAL TRANSFORMATIONS ---
        "reshape" => smallvec![eval_reshape(&in_tensors[0], &eqn.params)],
        "transpose" => smallvec![eval_transpose(&in_tensors[0], &eqn.params)],
        "broadcast_in_dim" => smallvec![eval_broadcast_in_dim(&in_tensors[0], &eqn.params)],
        "slice" => smallvec![eval_slice(&in_tensors[0], &eqn.params)],
        "dynamic_slice" => smallvec![eval_dynamic_slice(&in_tensors[0], &eqn.params)],
        "squeeze" => smallvec![eval_squeeze(&in_tensors[0], &eqn.params)],
        "gather" => {
            let indices_val = in_vals.get(1).and_then(|v| v.as_ref());
            smallvec![eval_gather(
                &in_tensors[0],
                &in_tensors[1],
                indices_val,
                &eqn.params
            )]
        }
        "scatter" | "scatter-add" | "scatter-sub" | "scatter-mul" | "scatter-min"
        | "scatter-max" => {
            let indices_val = in_vals.get(1).and_then(|v| v.as_ref());
            smallvec![eval_scatter(
                eqn.primitive.as_str(),
                &in_tensors,
                indices_val,
                acc
            )]
        }
        "dynamic_update_slice" => {
            let indices_val = in_vals.get(2).and_then(|v| v.as_ref());
            smallvec![eval_dynamic_update_slice(&in_tensors, indices_val, acc)]
        }
        "concatenate" => smallvec![eval_concatenate(&in_tensors, &eqn.params)],
        "stack" => smallvec![eval_stack(&in_tensors, &eqn.params)],
        "rev" => smallvec![eval_rev(&in_tensors[0], &eqn.params)],
        "pad" => smallvec![eval_pad(&in_tensors[0], in_tensors.get(1))],
        "iota" => smallvec![eval_iota(&eqn.params)],

        // --- CONTRACTIONS & REDUCTIONS ---
        "reduce_and" | "reduce_or" => smallvec![eval_reduce_zero_dep(&in_tensors[0], &eqn.params)],
        "reduce_sum" | "reduce_max" | "reduce_min" | "reduce_prod" | "reduce_xor" => {
            smallvec![eval_reduce_sum(&in_tensors[0], &eqn.params)]
        }
        "dot_general" => {
            let lhs_nl = env.is_atom_nonlinear(&eqn.invars[0]);
            let rhs_nl = env.is_atom_nonlinear(&eqn.invars[1]);
            smallvec![eval_dot_general(
                &in_tensors[0],
                &in_tensors[1],
                lhs_nl,
                rhs_nl,
                &eqn.params,
                acc,
            )]
        }

        // --- HIGHER-ORDER SUB-GRAPHS ---
        "scan" => {
            let (ovar, stop) = eval_scan(&in_tensors, &eqn.params, acc, first_n, debug, path);
            if stop {
                return true;
            }
            ovar
        }
        "pjit" | "jit" | "remat2" | "map" | "cond" | "switch" | "while" | "custom_vjp_call"
        | "custom_jvp_call" => {
            let (ovar, stop) = eval_subgraph(&in_tensors, &eqn.params, acc, first_n, debug, path);
            if stop {
                return true;
            }
            ovar
        }

        // --- FALLBACK FOR UNKNOWN PRIMITIVES ---
        _ => {
            if in_tensors.is_empty() {
                smallvec![TensorNode::scalar_empty()]
            } else {
                for tensor in &in_tensors {
                    for node in &tensor.elements {
                        if !node.d1.is_empty() {
                            acc.record_self_interactions(&node.d1);
                        }
                    }
                }
                smallvec![in_tensors[0].clone()]
            }
        }
    };

    // println!(
    //     "Equation done: primitive = {}, invars = {:?}, outvars = {:?}",
    //     eqn.primitive,
    //     in_tensors
    //         .iter()
    //         .map(|i| i.shape.clone())
    //         .collect::<Vec<_>>(),
    //     out_tensors
    //         .iter()
    //         .map(|o| o.shape.clone())
    //         .collect::<Vec<_>>()
    // );

    // 3. Store output tensors and concrete values into environment
    if let Some(cv) = concrete_out {
        if let Some(&first_out) = eqn.outvars.first() {
            env.insert_val(first_out, cv);
        }
    }

    for (&var_id, out_tensor) in eqn.outvars.iter().zip(out_tensors) {
        env.insert(var_id, out_tensor);
    }
    false
}
