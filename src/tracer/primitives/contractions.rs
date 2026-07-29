use std::collections::HashMap;

use serde_json::Value;
use smallvec::SmallVec;

use crate::tracer::accumulator::CouplingAccumulator;
use crate::tracer::interpreter::OutTensors;
use crate::tracer::jaxpr::VarId;
use crate::tracer::primitives::{parse_axes, parse_usize_array};
use crate::tracer::sets::{D1Set, DependencyNode, union_u32};
use crate::tracer::tensor::{TensorNode, compute_strides, flat_to_multi_idx, multi_to_flat_idx};

/// Evaluates dense non-linear linear-algebra primitives
/// ("lu", "custom_linear_solve", "triangular_solve", "lu_solve", "cholesky", "eig", "eigh", "qr", "svd").
pub fn eval_dense_linalg(
    in_tensors: &[TensorNode],
    outvars: &[VarId],
    var_shapes: &HashMap<VarId, Vec<usize>>,
    acc: &mut CouplingAccumulator,
) -> OutTensors {
    let mut union_d1 = D1Set::new();
    for tensor in in_tensors {
        for node in &tensor.elements {
            if !node.d1.is_empty() {
                union_d1 = union_u32(&union_d1, &node.d1);
            }
        }
    }

    if !union_d1.is_empty() {
        acc.record_self_interactions(&union_d1);
    }

    let mut out_tensors = SmallVec::with_capacity(outvars.len());
    let node = DependencyNode { d1: union_d1 };

    for &out_var_id in outvars {
        let shape = var_shapes.get(&out_var_id).cloned().unwrap_or_default();
        let len: usize = if shape.is_empty() {
            1
        } else {
            shape.iter().product()
        };
        let elements = vec![node.clone(); len];
        out_tensors.push(TensorNode::new(elements, shape));
    }

    out_tensors
}

/// Evaluates discrete boolean reductions (reduce_and, reduce_or) with zero continuous dependencies.
pub fn eval_reduce_zero_dep(a: &TensorNode, params: &Value) -> TensorNode {
    let axes = parse_axes(&params["axes"], a.ndim());
    let kept_axes: Vec<usize> = (0..a.ndim()).filter(|axis| !axes.contains(axis)).collect();
    let out_shape: Vec<usize> = kept_axes.iter().map(|&d| a.shape[d]).collect();
    let total_out_len: usize = if out_shape.is_empty() {
        1
    } else {
        out_shape.iter().product()
    };
    TensorNode::new(vec![DependencyNode::empty(); total_out_len], out_shape)
}

/// Evaluates axis reductions (reduce_sum, reduce_max, reduce_min, reduce_prod, reduce_xor)
/// by unioning dependency sets along reduced axes.
pub fn eval_reduce(a: &TensorNode, params: &Value) -> TensorNode {
    let axes = parse_axes(&params["axes"], a.ndim());
    if axes.is_empty() || a.ndim() == 0 {
        return a.clone();
    }

    let in_shape = &a.shape;
    let kept_axes: Vec<usize> = (0..a.ndim()).filter(|axis| !axes.contains(axis)).collect();

    let out_shape: Vec<usize> = kept_axes.iter().map(|&d| in_shape[d]).collect();
    let total_out_len: usize = if out_shape.is_empty() {
        1
    } else {
        out_shape.iter().product()
    };

    let in_strides = compute_strides(in_shape);
    let out_strides = compute_strides(&out_shape);

    let mut out_elements = vec![DependencyNode::default(); total_out_len];
    let mut in_multi = vec![0; a.ndim()];
    let mut out_multi = vec![0; out_shape.len()];

    for (in_flat, in_node) in a.elements.iter().enumerate() {
        flat_to_multi_idx(in_flat, &in_strides, &mut in_multi);

        for (out_dim, &in_dim) in kept_axes.iter().enumerate() {
            out_multi[out_dim] = in_multi[in_dim];
        }

        let out_flat = multi_to_flat_idx(&out_multi, &out_strides);

        out_elements[out_flat].d1 = union_u32(&out_elements[out_flat].d1, &in_node.d1);
    }

    TensorNode::new(out_elements, out_shape)
}

pub use eval_reduce as eval_reduce_sum;

/// Parses JAX `dimension_numbers` parameter supporting all JSON object and array variants.
pub fn parse_dimension_numbers(
    dim_nums: &Value,
) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
    if dim_nums.is_null() {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }

    if dim_nums.is_object() {
        let lhs_contract = if let Some(v) = dim_nums.get("lhs_contracting_dimensions") {
            parse_usize_array(v)
        } else if let Some(v) = dim_nums.get("contracting").and_then(|c| c.get(0)) {
            parse_usize_array(v)
        } else {
            Vec::new()
        };

        let rhs_contract = if let Some(v) = dim_nums.get("rhs_contracting_dimensions") {
            parse_usize_array(v)
        } else if let Some(v) = dim_nums.get("contracting").and_then(|c| c.get(1)) {
            parse_usize_array(v)
        } else {
            Vec::new()
        };

        let lhs_batch = if let Some(v) = dim_nums.get("lhs_batch_dimensions") {
            parse_usize_array(v)
        } else if let Some(v) = dim_nums.get("batch").and_then(|b| b.get(0)) {
            parse_usize_array(v)
        } else {
            Vec::new()
        };

        let rhs_batch = if let Some(v) = dim_nums.get("rhs_batch_dimensions") {
            parse_usize_array(v)
        } else if let Some(v) = dim_nums.get("batch").and_then(|b| b.get(1)) {
            parse_usize_array(v)
        } else {
            Vec::new()
        };

        return (lhs_contract, rhs_contract, lhs_batch, rhs_batch);
    }

    if let Some(arr) = dim_nums.as_array()
        && !arr.is_empty()
    {
        let contracting = &arr[0];
        let batch = if arr.len() > 1 { &arr[1] } else { &Value::Null };

        let lhs_contract = contracting
            .get(0)
            .map(parse_usize_array)
            .unwrap_or_default();
        let rhs_contract = contracting
            .get(1)
            .map(parse_usize_array)
            .unwrap_or_default();
        let lhs_batch = batch.get(0).map(parse_usize_array).unwrap_or_default();
        let rhs_batch = batch.get(1).map(parse_usize_array).unwrap_or_default();

        return (lhs_contract, rhs_contract, lhs_batch, rhs_batch);
    }

    (Vec::new(), Vec::new(), Vec::new(), Vec::new())
}

/// Evaluates dot_general (matrix multiplication / tensor contractions).
pub fn eval_dot_general(
    lhs: &TensorNode,
    rhs: &TensorNode,
    lhs_is_nonlinear: bool,
    rhs_is_nonlinear: bool,
    params: &Value,
    acc: &mut CouplingAccumulator,
) -> TensorNode {
    let (lhs_contract, rhs_contract, lhs_batch, rhs_batch) =
        parse_dimension_numbers(&params["dimension_numbers"]);

    let lhs_free: Vec<usize> = (0..lhs.ndim())
        .filter(|d| !lhs_contract.contains(d) && !lhs_batch.contains(d))
        .collect();
    let rhs_free: Vec<usize> = (0..rhs.ndim())
        .filter(|d| !rhs_contract.contains(d) && !rhs_batch.contains(d))
        .collect();

    let mut out_shape = Vec::new();
    for &d in &lhs_batch {
        out_shape.push(lhs.shape[d]);
    }
    for &d in &lhs_free {
        out_shape.push(lhs.shape[d]);
    }
    for &d in &rhs_free {
        out_shape.push(rhs.shape[d]);
    }

    let contract_shape: Vec<usize> = lhs_contract.iter().map(|&d| lhs.shape[d]).collect();
    let total_out_len: usize = if out_shape.is_empty() {
        1
    } else {
        out_shape.iter().product()
    };
    let total_contract_len: usize = if contract_shape.is_empty() {
        1
    } else {
        contract_shape.iter().product()
    };

    let lhs_strides = compute_strides(&lhs.shape);
    let rhs_strides = compute_strides(&rhs.shape);
    let out_strides = compute_strides(&out_shape);
    let contract_strides = compute_strides(&contract_shape);

    let is_batched = !lhs_batch.is_empty()
        && !rhs_batch.is_empty()
        && lhs_batch[0] == 0
        && rhs_batch[0] == 0
        && lhs.ndim() > 1
        && rhs.ndim() > 1;

    if is_batched {
        let b_size = lhs.shape[0];
        let s_a = lhs.len() / b_size;
        let s_b = rhs.len() / b_size;

        let mut a_active: Vec<D1Set> = vec![D1Set::new(); b_size];
        for b in 0..b_size {
            for elem_idx in (b * s_a)..((b + 1) * s_a) {
                if !lhs.elements[elem_idx].d1.is_empty() {
                    a_active[b] = union_u32(&a_active[b], &lhs.elements[elem_idx].d1);
                }
            }
        }

        let mut b_active: Vec<D1Set> = vec![D1Set::new(); b_size];
        for b in 0..b_size {
            for elem_idx in (b * s_b)..((b + 1) * s_b) {
                if !rhs.elements[elem_idx].d1.is_empty() {
                    b_active[b] = union_u32(&b_active[b], &rhs.elements[elem_idx].d1);
                }
            }
        }

        for b in 0..b_size {
            if !a_active[b].is_empty() && !b_active[b].is_empty() {
                acc.record_cross_interactions(&a_active[b], &b_active[b]);
                if lhs_is_nonlinear {
                    acc.record_self_interactions(&a_active[b]);
                }
                if rhs_is_nonlinear {
                    acc.record_self_interactions(&b_active[b]);
                }
            }
        }

        let s_out = total_out_len / b_size;
        let mut out_elements = Vec::with_capacity(total_out_len);
        for b in 0..b_size {
            let c_active_b = union_u32(&a_active[b], &b_active[b]);
            for _ in 0..s_out {
                out_elements.push(DependencyNode {
                    d1: c_active_b.clone(),
                });
            }
        }

        return TensorNode::new(out_elements, out_shape);
    }

    let mut out_elements = vec![DependencyNode::default(); total_out_len];

    let n_batch = lhs_batch.len();
    let n_lhs_free = lhs_free.len();

    let mut out_multi = vec![0; out_shape.len()];
    let mut contract_multi = vec![0; contract_shape.len()];
    let mut lhs_multi = vec![0; lhs.ndim()];
    let mut rhs_multi = vec![0; rhs.ndim()];

    for out_flat in 0..total_out_len {
        flat_to_multi_idx(out_flat, &out_strides, &mut out_multi);

        let batch_indices = &out_multi[..n_batch];
        let lhs_free_indices = &out_multi[n_batch..n_batch + n_lhs_free];
        let rhs_free_indices = &out_multi[n_batch + n_lhs_free..];

        let mut d1_accumulated = D1Set::new();

        for c_flat in 0..total_contract_len {
            flat_to_multi_idx(c_flat, &contract_strides, &mut contract_multi);

            for (idx, &d) in lhs_batch.iter().enumerate() {
                lhs_multi[d] = batch_indices[idx];
            }
            for (idx, &d) in lhs_free.iter().enumerate() {
                lhs_multi[d] = lhs_free_indices[idx];
            }
            for (idx, &d) in lhs_contract.iter().enumerate() {
                lhs_multi[d] = contract_multi[idx];
            }

            for (idx, &d) in rhs_batch.iter().enumerate() {
                rhs_multi[d] = batch_indices[idx];
            }
            for (idx, &d) in rhs_free.iter().enumerate() {
                rhs_multi[d] = rhs_free_indices[idx];
            }
            for (idx, &d) in rhs_contract.iter().enumerate() {
                rhs_multi[d] = contract_multi[idx];
            }

            let lhs_flat = multi_to_flat_idx(&lhs_multi, &lhs_strides);
            let rhs_flat = multi_to_flat_idx(&rhs_multi, &rhs_strides);

            let node_lhs = &lhs.elements[lhs_flat];
            let node_rhs = &rhs.elements[rhs_flat];

            // Record cross-interactions: LHS_k * RHS_k if both contain active DOFs
            if !node_lhs.d1.is_empty() && !node_rhs.d1.is_empty() {
                acc.record_cross_interactions(&node_lhs.d1, &node_rhs.d1);
                if lhs_is_nonlinear {
                    acc.record_self_interactions(&node_lhs.d1);
                }
                if rhs_is_nonlinear {
                    acc.record_self_interactions(&node_rhs.d1);
                }
            }

            let product_d1 = union_u32(&node_lhs.d1, &node_rhs.d1);
            d1_accumulated = union_u32(&d1_accumulated, &product_d1);
        }

        out_elements[out_flat] = DependencyNode { d1: d1_accumulated };
    }

    TensorNode::new(out_elements, out_shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_eval_reduce_axis_and_negative() {
        let node1 = DependencyNode::singleton(0);
        let node2 = DependencyNode::singleton(1);
        let tensor = TensorNode::new(
            vec![node1.clone(), node2.clone(), node1.clone(), node2.clone()],
            vec![2, 2],
        );

        // Reduce along axis -1 (last axis)
        let params = serde_json::json!({ "axes": -1 });
        let out = eval_reduce(&tensor, &params);
        assert_eq!(out.shape, vec![2]);
        assert_eq!(out.elements[0].d1.as_slice(), &[0, 1]);

        // Reduce along axis 0 as integer
        let params_single = serde_json::json!({ "axes": 0 });
        let out_single = eval_reduce(&tensor, &params_single);
        assert_eq!(out_single.shape, vec![2]);
    }

    #[test]
    fn test_eval_dense_linalg_lu() {
        let node1 = DependencyNode::singleton(0);
        let node2 = DependencyNode::singleton(1);
        let in_matrix = TensorNode::new(
            vec![node1.clone(), node2.clone(), node1.clone(), node2.clone()],
            vec![2, 2],
        );

        let mut var_shapes = HashMap::new();
        var_shapes.insert(10, vec![2, 2]); // LU factors
        var_shapes.insert(11, vec![2]); // Pivots

        let outvars = vec![10, 11];
        let mut acc = CouplingAccumulator::new();

        let outputs = eval_dense_linalg(&[in_matrix], &outvars, &var_shapes, &mut acc);

        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0].shape, vec![2, 2]);
        assert_eq!(outputs[1].shape, vec![2]);

        // Verify every output element has union d1 set [0, 1]
        assert_eq!(outputs[0].elements[0].d1.as_slice(), &[0, 1]);
        assert_eq!(outputs[1].elements[0].d1.as_slice(), &[0, 1]);

        // Verify dense self-coupling recorded (pair 0-1)
        let (rows, _cols) = acc.finalize(false);
        assert!(!rows.is_empty());
    }

    #[test]
    fn test_parse_dimension_numbers_nested_array() {
        let json_params = serde_json::json!({
            "dimension_numbers": [[[3], [2]], [[0, 1], [0, 1]]]
        });
        let (lhs_contract, rhs_contract, lhs_batch, rhs_batch) =
            parse_dimension_numbers(&json_params["dimension_numbers"]);

        assert_eq!(lhs_contract, vec![3]);
        assert_eq!(rhs_contract, vec![2]);
        assert_eq!(lhs_batch, vec![0, 1]);
        assert_eq!(rhs_batch, vec![0, 1]);
    }
}
