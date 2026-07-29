use serde_json::Value;
use smallvec::SmallVec;

use crate::tracer::accumulator::CouplingAccumulator;
use crate::tracer::env::Environment;
use crate::tracer::interpreter::{OutTensors, execute_jaxpr};
use crate::tracer::jaxpr::Jaxpr;
use crate::tracer::sets::DependencyNode;
use crate::tracer::tensor::TensorNode;

/// Evaluates the JAX `scan` primitive.
pub fn eval_scan(
    in_tensors: &[TensorNode],
    params: &Value,
    acc: &mut CouplingAccumulator,
    first_n: &mut Vec<usize>,
    debug: bool,
    path: &[usize],
) -> (OutTensors, bool) {
    // 1. Extract scan parameters
    let num_consts = params["num_consts"].as_u64().unwrap_or(0) as usize;
    let num_carry = params["num_carry"].as_u64().unwrap_or(0) as usize;
    let length = params["length"].as_u64().unwrap_or(0) as usize;
    let reverse = params["reverse"].as_bool().unwrap_or(false);

    // Parse sub-JAXPR (handles direct Jaxpr or ClosedJaxpr {"jaxpr": ...})
    let sub_jaxpr = extract_sub_jaxpr(params).expect("Failed to parse scan sub-jaxpr");

    // 2. Partition inputs: [consts..., carry..., xs...]
    let const_tensors = &in_tensors[0..num_consts];
    let mut carry_tensors: Vec<TensorNode> =
        in_tensors[num_consts..num_consts + num_carry].to_vec();
    let xs_tensors = &in_tensors[num_consts + num_carry..];

    let num_ys = sub_jaxpr.outvars.len().saturating_sub(num_carry);
    let mut ys_buffers: Vec<Vec<TensorNode>> = vec![Vec::with_capacity(length); num_ys];

    // 3. Step-by-step scan loop
    for step in 0..length {
        let k = if reverse { length - 1 - step } else { step };

        // Slice input sequence tensors at lead dimension index k
        let xs_slices: Vec<TensorNode> = xs_tensors.iter().map(|x| slice_lead_dim(x, k)).collect();

        // Create isolated environment for nested sub-JAXPR
        let mut sub_env = create_sub_env(&sub_jaxpr);

        // Bind sub-JAXPR input variables (invars)
        let mut invar_idx = 0;

        // Constants
        for const_tensor in const_tensors {
            sub_env.insert(sub_jaxpr.invars[invar_idx], const_tensor.clone());
            invar_idx += 1;
        }

        // Current Carry state
        for carry_tensor in &carry_tensors {
            sub_env.insert(sub_jaxpr.invars[invar_idx], carry_tensor.clone());
            invar_idx += 1;
        }

        // Sliced sequence input x_k
        for x_slice in &xs_slices {
            sub_env.insert(sub_jaxpr.invars[invar_idx], x_slice.clone());
            invar_idx += 1;
        }

        // Execute step k of sub-JAXPR
        let stop = execute_jaxpr(&sub_jaxpr, &mut sub_env, acc, first_n, debug, path);
        if stop {
            return (SmallVec::new(), true);
        }

        // Retrieve sub-JAXPR outputs (outvars)
        let mut outvar_idx = 0;

        // Update carry state for next step
        for carry_slot in carry_tensors.iter_mut() {
            let out_var_id = sub_jaxpr.outvars[outvar_idx];
            *carry_slot = sub_env.fetch_input(out_var_id);
            outvar_idx += 1;
        }

        // Collect output sequence slice y_k
        for y_buf in ys_buffers.iter_mut() {
            let out_var_id = sub_jaxpr.outvars[outvar_idx];
            y_buf.push(sub_env.fetch_input(out_var_id));
            outvar_idx += 1;
        }
    }

    // 4. Assemble final outputs: [carry_out..., ys_stacked...]
    let mut out_tensors: OutTensors = SmallVec::new();

    // Final carry outputs
    for carry in carry_tensors {
        out_tensors.push(carry);
    }

    // Stacked y outputs
    for ys_buf in ys_buffers {
        let ys_ordered = if reverse {
            // Re-orient reverse outputs into natural 0..length order
            let mut rev_buf = ys_buf;
            rev_buf.reverse();
            rev_buf
        } else {
            ys_buf
        };
        out_tensors.push(stack_lead_dim(&ys_ordered, length));
    }

    (out_tensors, false)
}

/// Evaluates single-pass higher-order subgraphs (e.g. `pjit`, `jit`, `remat2`, `map`).
pub fn eval_subgraph(
    in_tensors: &[TensorNode],
    params: &Value,
    acc: &mut CouplingAccumulator,
    first_n: &mut Vec<usize>,
    debug: bool,
    path: &[usize],
) -> (OutTensors, bool) {
    let sub_jaxpr = match extract_sub_jaxpr(params) {
        Ok(j) => j,
        Err(e) => {
            eprintln!("Warning: Failed to parse subgraph: {e}");
            return (fallback_pass_through(in_tensors, acc), false);
        }
    };

    let mut sub_env = create_sub_env(&sub_jaxpr);

    let num_consts = sub_jaxpr.constvars.len();
    let num_invars = sub_jaxpr.invars.len();
    let total_expected = num_consts + num_invars;
    let num_inputs = in_tensors.len();

    let bind_var = |sub_env: &mut Environment, var_id: usize, tensor: TensorNode| {
        let expected_shape = sub_jaxpr.var_shapes.get(&var_id);
        let adapted = match expected_shape {
            Some(exp) if exp != &tensor.shape && tensor.len() == exp.iter().product::<usize>() => {
                TensorNode::new(tensor.elements, exp.clone())
            }
            _ => tensor,
        };
        sub_env.insert(var_id, adapted);
    };

    if num_inputs == total_expected {
        // Standard case: in_tensors provides [constvars..., invars...]
        for (i, &const_var_id) in sub_jaxpr.constvars.iter().enumerate() {
            bind_var(&mut sub_env, const_var_id, in_tensors[i].clone());
        }
        for (i, &in_var_id) in sub_jaxpr.invars.iter().enumerate() {
            bind_var(&mut sub_env, in_var_id, in_tensors[num_consts + i].clone());
        }
    } else if num_inputs > total_expected {
        // Extra prefix operands (e.g. cond predicate): bind from suffix
        let offset = num_inputs - total_expected;
        for (i, &const_var_id) in sub_jaxpr.constvars.iter().enumerate() {
            bind_var(&mut sub_env, const_var_id, in_tensors[offset + i].clone());
        }
        for (i, &in_var_id) in sub_jaxpr.invars.iter().enumerate() {
            bind_var(
                &mut sub_env,
                in_var_id,
                in_tensors[offset + num_consts + i].clone(),
            );
        }
    } else if num_inputs == num_invars {
        // in_tensors provides only invars (constvars initialized by create_sub_env)
        for (i, &in_var_id) in sub_jaxpr.invars.iter().enumerate() {
            bind_var(&mut sub_env, in_var_id, in_tensors[i].clone());
        }
    } else if num_inputs > num_invars && num_consts == 0 {
        // Extra prefix operands with no constvars
        let offset = num_inputs - num_invars;
        for (i, &in_var_id) in sub_jaxpr.invars.iter().enumerate() {
            bind_var(&mut sub_env, in_var_id, in_tensors[offset + i].clone());
        }
    } else {
        // Fallback matching
        let mut const_idx = 0;
        let mut invar_idx = 0;
        for in_tensor in in_tensors {
            if const_idx < num_consts {
                bind_var(
                    &mut sub_env,
                    sub_jaxpr.constvars[const_idx],
                    in_tensor.clone(),
                );
                const_idx += 1;
            } else if invar_idx < num_invars {
                bind_var(&mut sub_env, sub_jaxpr.invars[invar_idx], in_tensor.clone());
                invar_idx += 1;
            }
        }
    }

    // Execute sub-JAXPR graph
    let stop = execute_jaxpr(&sub_jaxpr, &mut sub_env, acc, first_n, debug, path);
    if stop {
        return (SmallVec::new(), true);
    }

    // Retrieve sub-JAXPR outputs (outvars)
    let mut out_tensors: OutTensors = SmallVec::with_capacity(sub_jaxpr.outvars.len());
    for &out_var_id in &sub_jaxpr.outvars {
        out_tensors.push(sub_env.fetch_input(out_var_id));
    }

    (out_tensors, false)
}

/// Fallback evaluation when a subgraph cannot be parsed.
pub fn fallback_pass_through(
    in_tensors: &[TensorNode],
    acc: &mut CouplingAccumulator,
) -> OutTensors {
    if in_tensors.is_empty() {
        smallvec::smallvec![TensorNode::scalar_empty()]
    } else {
        for tensor in in_tensors {
            for node in &tensor.elements {
                if !node.d1.is_empty() {
                    acc.record_self_interactions(&node.d1);
                }
            }
        }
        smallvec::smallvec![in_tensors[0].clone()]
    }
}

// =============================================================================
// Helper Functions
// =============================================================================

/// Extracts nested JAXPR from equation parameters.
/// Supports "jaxpr", "subjaxpr", "body_jaxpr", "call_jaxpr", and "branches".
pub fn extract_sub_jaxpr(params: &Value) -> Result<Jaxpr, String> {
    if let Some(val) = params
        .get("jaxpr")
        .or_else(|| params.get("subjaxpr"))
        .or_else(|| params.get("body_jaxpr"))
        .or_else(|| params.get("call_jaxpr"))
    {
        return parse_sub_jaxpr(val);
    }
    if let Some(branches) = params.get("branches").and_then(|b| b.as_array())
        && let Some(first_branch) = branches.first()
    {
        return parse_sub_jaxpr(first_branch);
    }
    Err("Missing subgraph parameter in params".to_string())
}

/// Helper to parse nested JAXPR from JSON.
pub fn parse_sub_jaxpr(val: &Value) -> Result<Jaxpr, String> {
    if let Ok(jaxpr) = serde_json::from_value::<Jaxpr>(val.clone()) {
        Ok(jaxpr)
    } else if let Some(inner) = val.get("jaxpr") {
        serde_json::from_value::<Jaxpr>(inner.clone())
            .map_err(|e| format!("Failed to parse nested jaxpr: {e}"))
    } else {
        Err("Missing 'jaxpr' key in parameter".to_string())
    }
}

/// Creates an isolated environment for a sub-JAXPR, initializing constvars.
pub fn create_sub_env(sub_jaxpr: &Jaxpr) -> Environment {
    // println!(
    //     "Creating subgraph environment: constvars={:?}, invars={:?}, outvars={:?}",
    //     sub_jaxpr.constvars, sub_jaxpr.invars, sub_jaxpr.outvars
    // );
    let mut sub_env = Environment::from_jaxpr(sub_jaxpr);

    // Initialize invars with empty dependencies (for parameters and carry)
    for in_var_id in &sub_jaxpr.invars {
        let shape = &sub_jaxpr.var_shapes[in_var_id];
        let len: usize = if shape.is_empty() {
            1
        } else {
            shape.iter().product()
        };
        let elements = vec![DependencyNode::empty(); len];
        sub_env.insert(*in_var_id, TensorNode::new(elements, shape.clone()));
    }

    // Initialize constvars with empty dependencies
    for const_var_id in &sub_jaxpr.constvars {
        let shape = sub_jaxpr.var_shapes.get(const_var_id);
        let shape_vec = shape.cloned().unwrap_or_default();
        let len: usize = if shape_vec.is_empty() {
            1
        } else {
            shape_vec.iter().product()
        };
        let elements = vec![crate::tracer::sets::DependencyNode::empty(); len];
        sub_env.insert(*const_var_id, TensorNode::new(elements, shape_vec));
    }

    sub_env
}

/// Slices a TensorNode along lead dimension index k.
fn slice_lead_dim(tensor: &TensorNode, k: usize) -> TensorNode {
    if tensor.ndim() == 0 {
        return tensor.clone();
    }

    let outer_len = tensor.shape[0];
    debug_assert!(
        k < outer_len,
        "Index {} out of bounds for lead dim {}",
        k,
        outer_len
    );

    let inner_shape = tensor.shape[1..].to_vec();
    let inner_len: usize = if inner_shape.is_empty() {
        1
    } else {
        inner_shape.iter().product()
    };

    let start = k * inner_len;
    let end = start + inner_len;
    let elements = tensor.elements[start..end].to_vec();

    TensorNode::new(elements, inner_shape)
}

/// Stacks a vector of slice TensorNodes along lead dimension 0.
fn stack_lead_dim(slices: &[TensorNode], length: usize) -> TensorNode {
    if slices.is_empty() {
        return TensorNode::scalar_empty();
    }

    let inner_shape = &slices[0].shape;
    let mut out_shape = vec![length];
    out_shape.extend_from_slice(inner_shape);

    let inner_len = slices[0].len();
    let mut total_elements = Vec::with_capacity(length * inner_len);

    for slice in slices {
        total_elements.extend_from_slice(&slice.elements);
    }

    TensorNode::new(total_elements, out_shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tracer::sets::DependencyNode;

    #[test]
    fn test_eval_subgraph_jit_mul() {
        let sub_jaxpr_json = serde_json::json!({
            "constvars": [],
            "invars": [0, 1],
            "outvars": [2],
            "num_total_vars": 3,
            "var_shapes": {
                "0": [2],
                "1": [2],
                "2": [2]
            },
            "eqns": [
                {
                    "primitive": "mul",
                    "invars": [
                        {"type": "Var", "value": 0},
                        {"type": "Var", "value": 1}
                    ],
                    "outvars": [2],
                    "params": {}
                }
            ]
        });

        let params = serde_json::json!({
            "jaxpr": sub_jaxpr_json
        });

        let in0 = TensorNode::new(
            vec![DependencyNode::singleton(0), DependencyNode::singleton(1)],
            vec![2],
        );
        let in1 = TensorNode::new(
            vec![DependencyNode::singleton(2), DependencyNode::singleton(3)],
            vec![2],
        );

        let mut acc = CouplingAccumulator::new();
        let (outputs, _stop) =
            eval_subgraph(&[in0, in1], &params, &mut acc, &mut Vec::new(), false, &[]);

        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].shape, vec![2]);

        // Verify non-linear coupling recorded
        let (rows, _cols) = acc.finalize(false);
        assert!(!rows.is_empty());
    }

    #[test]
    fn test_eval_subgraph_constvars_and_invars_offset() {
        // Sub-JAXPR has constvars: [0] (shape [1, 4]) and invars: [1] (shape [3, 4])
        let sub_jaxpr_json = serde_json::json!({
            "constvars": [0],
            "invars": [1],
            "outvars": [2],
            "num_total_vars": 3,
            "var_shapes": {
                "0": [1, 4],
                "1": [3, 4],
                "2": [3, 4]
            },
            "eqns": [
                {
                    "primitive": "add",
                    "invars": [
                        {"type": "Var", "value": 0},
                        {"type": "Var", "value": 1}
                    ],
                    "outvars": [2],
                    "params": {}
                }
            ]
        });

        let params = serde_json::json!({
            "jaxpr": sub_jaxpr_json
        });

        // Outer equation passes 2 tensors: [const_tensor (shape 1,4), invar_tensor (shape 3,4)]
        let const_tensor = TensorNode::new(vec![DependencyNode::empty(); 4], vec![1, 4]);
        let invar_tensor = TensorNode::new(vec![DependencyNode::singleton(0); 12], vec![3, 4]);

        let mut acc = CouplingAccumulator::new();
        let (outputs, _stop) = eval_subgraph(
            &[const_tensor, invar_tensor],
            &params,
            &mut acc,
            &mut Vec::new(),
            false,
            &[],
        );

        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].shape, vec![3, 4]);
    }
}
