use serde_json::Value;
use smallvec::SmallVec;

use crate::tracer::accumulator::CouplingAccumulator;
use crate::tracer::env::Environment;
use crate::tracer::interpreter::{OutTensors, execute_jaxpr};
use crate::tracer::jaxpr::Jaxpr;
use crate::tracer::tensor::TensorNode;

/// Evaluates the JAX `scan` primitive.
pub fn eval_scan(
    in_tensors: &[TensorNode],
    params: &Value,
    acc: &mut CouplingAccumulator,
) -> OutTensors {
    // 1. Extract scan parameters
    let num_consts = params["num_consts"].as_u64().unwrap_or(0) as usize;
    let num_carry = params["num_carry"].as_u64().unwrap_or(0) as usize;
    let length = params["length"].as_u64().unwrap_or(0) as usize;
    let reverse = params["reverse"].as_bool().unwrap_or(false);

    // Parse sub-JAXPR (handles direct Jaxpr or ClosedJaxpr {"jaxpr": ...})
    let sub_jaxpr_val = params
        .get("jaxpr")
        .or_else(|| params.get("subjaxpr"))
        .expect("Missing sub-jaxpr parameter in scan");
    let sub_jaxpr = parse_sub_jaxpr(sub_jaxpr_val).expect("Failed to parse scan sub-jaxpr");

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
        let mut sub_env = Environment::from_jaxpr(&sub_jaxpr);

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
        execute_jaxpr(&sub_jaxpr, &mut sub_env, acc);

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

    out_tensors
}

// =============================================================================
// Helper Functions
// =============================================================================

/// Helper to parse nested JAXPR from JSON.
fn parse_sub_jaxpr(val: &Value) -> Result<Jaxpr, String> {
    if let Ok(jaxpr) = serde_json::from_value::<Jaxpr>(val.clone()) {
        Ok(jaxpr)
    } else if let Some(inner) = val.get("jaxpr") {
        serde_json::from_value::<Jaxpr>(inner.clone())
            .map_err(|e| format!("Failed to parse nested jaxpr: {e}"))
    } else {
        Err("Missing 'jaxpr' key in parameter".to_string())
    }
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
