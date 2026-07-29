use smallvec::{SmallVec, smallvec};

use crate::tracer::accumulator::CouplingAccumulator;
use crate::tracer::env::Environment;
use crate::tracer::jaxpr::{Jaxpr, JaxprEqn};
use crate::tracer::primitives::contractions::{eval_dot_general, eval_reduce_sum};
use crate::tracer::primitives::elementwise::{
    eval_binary_nonlinear_general, eval_div, eval_integer_pow, eval_linear_binary, eval_mul,
    eval_pow, eval_unary_nonlinear,
};
use crate::tracer::primitives::layout::{
    eval_broadcast_in_dim, eval_gather, eval_reshape, eval_slice, eval_squeeze, eval_transpose,
};
use crate::tracer::primitives::subgraph::eval_scan;
use crate::tracer::tensor::TensorNode;

/// Stack-allocated output container for equation evaluations.
/// Fits 1 TensorNode inline on the stack with zero heap allocation.
pub type OutTensors = SmallVec<[TensorNode; 1]>;

/// Main entry point: Executes a JAXPR computational graph top-to-bottom.
pub fn execute_jaxpr(jaxpr: &Jaxpr, env: &mut Environment, acc: &mut CouplingAccumulator) {
    for (i, eqn) in jaxpr.eqns.iter().enumerate() {
        println!("Executing equation: {:?}", i);
        eval_equation(eqn, env, acc);
    }
}

/// Evaluates a single JAXPR equation by dispatching to specialized primitive modules.
fn eval_equation(eqn: &JaxprEqn, env: &mut Environment, acc: &mut CouplingAccumulator) {
    // 1. Resolve input atoms into owned TensorNodes
    let in_tensors: Vec<TensorNode> = eqn
        .invars
        .iter()
        .map(|atom| env.resolve_atom(atom))
        .collect();

    // 2. Dispatch primitive logic
    let out_tensors: OutTensors = match eqn.primitive.as_str() {
        // --- LINEAR ELEMENTWISE ---
        "add" | "sub" => {
            smallvec![eval_linear_binary(&in_tensors[0], &in_tensors[1])]
        }
        "neg" | "convert_element_type" | "copy" | "stop_gradient" | "real" | "imag" => {
            smallvec![in_tensors[0].clone()]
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
        "atan2" | "rem" => {
            smallvec![eval_binary_nonlinear_general(
                &in_tensors[0],
                &in_tensors[1],
                acc,
            )]
        }

        // --- NON-LINEAR UNARY ---
        "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "exp" | "exp2" | "expm1" | "log"
        | "log1p" | "log2" | "sqrt" | "rsqrt" | "cbrt" | "tanh" | "sinh" | "cosh" | "atanh"
        | "asinh" | "acosh" | "erf" | "erfc" | "logistic" | "abs" => {
            smallvec![eval_unary_nonlinear(&in_tensors[0], acc)]
        }
        "integer_pow" => {
            let y = eqn.params.get("y").and_then(|v| v.as_i64()).unwrap_or(1);
            smallvec![eval_integer_pow(&in_tensors[0], y, acc)]
        }

        // --- LAYOUT & SPATIAL TRANSFORMATIONS ---
        "reshape" => {
            println!("Evaluating reshape for eqn: {:?}", eqn);
            smallvec![eval_reshape(&in_tensors[0], &eqn.params)]
        }
        "transpose" => smallvec![eval_transpose(&in_tensors[0], &eqn.params)],
        "broadcast_in_dim" => smallvec![eval_broadcast_in_dim(&in_tensors[0], &eqn.params)],
        "slice" => smallvec![eval_slice(&in_tensors[0], &eqn.params)],
        "squeeze" => smallvec![eval_squeeze(&in_tensors[0], &eqn.params)],
        "gather" => smallvec![eval_gather(&in_tensors[0], &in_tensors[1], &eqn.params)],

        // --- CONTRACTIONS & REDUCTIONS ---
        "reduce_sum" => smallvec![eval_reduce_sum(&in_tensors[0], &eqn.params)],
        "dot_general" => smallvec![eval_dot_general(
            &in_tensors[0],
            &in_tensors[1],
            &eqn.params,
            acc,
        )],

        // --- HIGHER-ORDER SUB-GRAPHS ---
        "scan" => eval_scan(&in_tensors, &eqn.params, acc),

        "pjit" | "jit" | "remat2" => {
            if let Some(sub_jaxpr_val) = eqn.params.get("jaxpr")
                && let Ok(sub_jaxpr) = serde_json::from_value::<Jaxpr>(sub_jaxpr_val.clone())
            {
                execute_jaxpr(&sub_jaxpr, env, acc);
                return;
            }
            smallvec![in_tensors[0].clone()]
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

    // 3. Store output tensors into environment
    for (&var_id, out_tensor) in eqn.outvars.iter().zip(out_tensors) {
        env.insert(var_id, out_tensor);
    }
}
