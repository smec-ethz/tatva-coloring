use serde_json::Value;

use crate::tracer::accumulator::CouplingAccumulator;
use crate::tracer::primitives::parse_usize_array;
use crate::tracer::sets::{D1Set, DependencyNode, union_u32};
use crate::tracer::tensor::{TensorNode, compute_strides, flat_to_multi_idx, multi_to_flat_idx};

/// Evaluates reshape primitive.
pub fn eval_reshape(a: &TensorNode, params: &Value) -> TensorNode {
    let new_shape = parse_usize_array(&params["new_sizes"]);
    a.reshape(new_shape)
}

/// Evaluates transpose primitive.
pub fn eval_transpose(a: &TensorNode, params: &Value) -> TensorNode {
    let perm = parse_usize_array(&params["permutation"]);
    a.transpose(&perm)
}

/// Evaluates broadcast_in_dim primitive.
pub fn eval_broadcast_in_dim(a: &TensorNode, params: &Value) -> TensorNode {
    let target_shape = parse_usize_array(&params["shape"]);
    let broadcast_dims = parse_usize_array(&params["broadcast_dimensions"]);
    a.broadcast_in_dim(&target_shape, &broadcast_dims)
}

/// Evaluates slice primitive.
pub fn eval_slice(a: &TensorNode, params: &Value) -> TensorNode {
    let ndim = a.ndim();
    if ndim == 0 {
        return a.clone();
    }

    let start = parse_usize_array(&params["start_indices"]);
    let start_bounds = if start.len() == ndim {
        start
    } else {
        vec![0; ndim]
    };

    let limit = parse_usize_array(&params["limit_indices"]);
    let limit_bounds = if limit.len() == ndim {
        limit
    } else {
        a.shape.clone()
    };

    let strides = parse_usize_array(&params["strides"]);
    let stride_bounds = if strides.len() == ndim {
        strides
    } else {
        vec![1; ndim]
    };

    a.slice(&start_bounds, &limit_bounds, &stride_bounds)
}

/// Evaluates squeeze primitive.
pub fn eval_squeeze(a: &TensorNode, params: &Value) -> TensorNode {
    let dims = parse_usize_array(&params["dimensions"]);
    let out_shape: Vec<usize> = a
        .shape
        .iter()
        .enumerate()
        .filter(|(idx, _)| !dims.contains(idx))
        .map(|(_, &size)| size)
        .collect();
    a.reshape(out_shape)
}

/// Evaluates iota (index sequence generator with zero dependencies).
pub fn eval_iota(params: &Value) -> TensorNode {
    let shape = parse_usize_array(&params["shape"]);
    let len: usize = if shape.is_empty() {
        1
    } else {
        shape.iter().product()
    };
    let elements = vec![DependencyNode::empty(); len];
    TensorNode::new(elements, shape)
}

/// Evaluates scatter primitives ("scatter", "scatter-add", "scatter-sub", "scatter-mul", "scatter-min", "scatter-max").
pub fn eval_scatter(
    primitive: &str,
    in_tensors: &[TensorNode],
    acc: &mut CouplingAccumulator,
) -> TensorNode {
    if in_tensors.is_empty() {
        return TensorNode::scalar_empty();
    }
    let operand = &in_tensors[0];
    if in_tensors.len() < 3 {
        return operand.clone();
    }
    let updates = &in_tensors[2];
    let is_nonlinear = primitive == "scatter-mul";

    // Union of all update element dependencies (global u_vals)
    let mut u_vals_d1 = D1Set::new();
    for node in &updates.elements {
        if !node.d1.is_empty() {
            u_vals_d1 = union_u32(&u_vals_d1, &node.d1);
        }
    }

    let mut out = operand.clone();

    if updates.len() == operand.len() {
        // Precise element-wise 1-to-1 scatter routing
        for (i, elem) in out.elements.iter_mut().enumerate() {
            let update_d1 = &updates.elements[i].d1;
            if !update_d1.is_empty() {
                if is_nonlinear && !elem.d1.is_empty() {
                    acc.record_cross_interactions(&elem.d1, update_d1);
                }
                elem.d1 = union_u32(&elem.d1, update_d1);
            }
        }
    } else {
        // Broadcast scatter routing
        for (i, elem) in out.elements.iter_mut().enumerate() {
            if i < updates.len() {
                let update_d1 = &updates.elements[i].d1;
                if !update_d1.is_empty() {
                    if is_nonlinear && !elem.d1.is_empty() {
                        acc.record_cross_interactions(&elem.d1, update_d1);
                    }
                    elem.d1 = union_u32(&elem.d1, update_d1);
                }
            } else if !u_vals_d1.is_empty() {
                if is_nonlinear && !elem.d1.is_empty() {
                    acc.record_cross_interactions(&elem.d1, &u_vals_d1);
                }
                elem.d1 = union_u32(&elem.d1, &u_vals_d1);
            }
        }
    }

    out
}

/// Evaluates the JAX `gather` primitive.
///
/// Extracts slices from `operand` at offsets specified by `start_indices`.
/// When numeric index values are untracked (symbolic dependency tracing),
/// this function conservatively unions candidate operand elements along gathered dimensions.
///
/// Handles `dimension_numbers` as either:
/// - List of lists: `[offset_dims, collapsed_slice_dims, start_index_map, ...]`
/// - JSON Object: `{"offset_dims": [...], "collapsed_slice_dims": [...], ...}`
pub fn eval_gather(operand: &TensorNode, start_indices: &TensorNode, params: &Value) -> TensorNode {
    let slice_sizes = parse_usize_array(&params["slice_sizes"]);
    let dnums = &params["dimension_numbers"];
    // extract dimension numbers safely, supporting both array and object formats
    let (offset_dims, collapsed_slice_dims, start_index_map) = if dnums.is_array() {
        let arr = dnums.as_array().unwrap();
        let offset = if !arr.is_empty() {
            parse_usize_array(&arr[0])
        } else {
            Vec::new()
        };
        let collapsed = if arr.len() > 1 {
            parse_usize_array(&arr[1])
        } else {
            Vec::new()
        };
        let start_map = if arr.len() > 2 {
            parse_usize_array(&arr[2])
        } else {
            Vec::new()
        };
        (offset, collapsed, start_map)
    } else {
        (
            parse_usize_array(&dnums["offset_dims"]),
            parse_usize_array(&dnums["collapsed_slice_dims"]),
            parse_usize_array(&dnums["start_index_map"]),
        )
    };

    let r_op = operand.ndim();

    // 1. Determine index tuple shape from start_indices
    let r_idx = start_indices.ndim();
    let k = start_index_map.len();
    let index_tuple_shape: &[usize] = if r_idx > 0 && k > 0 && start_indices.shape[r_idx - 1] == k {
        &start_indices.shape[..r_idx - 1]
    } else {
        &start_indices.shape
    };

    // 2. Identify uncollapsed slice dimensions
    let uncollapsed_slice_dims: Vec<usize> = (0..r_op)
        .filter(|d| !collapsed_slice_dims.contains(d))
        .collect();

    // 3. Build expected output shape according to JAX gather semantics
    let out_rank = index_tuple_shape.len() + uncollapsed_slice_dims.len();
    let mut out_shape = vec![0; out_rank];
    let mut idx_tuple_iter = index_tuple_shape.iter().copied();

    for d_out in 0..out_rank {
        if let Some(offset_pos) = offset_dims.iter().position(|&od| od == d_out) {
            let op_dim = uncollapsed_slice_dims[offset_pos];
            out_shape[d_out] = slice_sizes[op_dim];
        } else {
            out_shape[d_out] = idx_tuple_iter.next().unwrap_or(1);
        }
    }

    let total_out_len: usize = if out_shape.is_empty() {
        1
    } else {
        out_shape.iter().product()
    };
    let out_strides = compute_strides(&out_shape);
    let op_strides = compute_strides(&operand.shape);

    // 4. Candidate starting index ranges for each operand dimension
    let candidate_ranges: Vec<Vec<usize>> = (0..r_op)
        .map(|d| {
            if start_index_map.contains(&d) {
                let slice_sz = slice_sizes.get(d).copied().unwrap_or(1);
                let max_start = operand.shape[d].saturating_sub(slice_sz);
                (0..=max_start).collect()
            } else {
                vec![0]
            }
        })
        .collect();

    let mut out_elements = Vec::with_capacity(total_out_len);
    let mut out_multi = vec![0; out_rank];
    let mut slice_offsets = vec![0; r_op];
    let mut op_multi = vec![0; r_op];

    // 5. Gather dependencies for each output element
    for out_flat in 0..total_out_len {
        flat_to_multi_idx(out_flat, &out_strides, &mut out_multi);

        // Compute intra-slice offsets for each operand dimension
        for d in 0..r_op {
            if collapsed_slice_dims.contains(&d) {
                slice_offsets[d] = 0;
            } else if let Some(pos) = uncollapsed_slice_dims.iter().position(|&ud| ud == d) {
                let od = offset_dims[pos];
                slice_offsets[d] = out_multi[od];
            } else {
                slice_offsets[d] = 0;
            }
        }

        // Identify batch dimensions in output shape (dimensions not in offset_dims)
        let batch_dims: Vec<usize> = (0..out_rank).filter(|d| !offset_dims.contains(d)).collect();

        for d in 0..r_op {
            if let Some(pos) = start_index_map.iter().position(|&sd| sd == d) {
                if pos < batch_dims.len() {
                    let d_out = batch_dims[pos];
                    let c_idx = out_multi[d_out] % candidate_ranges[d].len();
                    op_multi[d] = candidate_ranges[d][c_idx] + slice_offsets[d];
                } else {
                    op_multi[d] = candidate_ranges[d][0] + slice_offsets[d];
                }
            } else {
                op_multi[d] = slice_offsets[d];
            }
        }

        let op_flat = multi_to_flat_idx(&op_multi, &op_strides);
        let d1_accumulated = operand.elements[op_flat].d1.clone();

        out_elements.push(DependencyNode { d1: d1_accumulated });
    }

    TensorNode::new(out_elements, out_shape)
}

/// Evaluates concatenate primitive (merging multiple tensors along an axis).
pub fn eval_concatenate(in_tensors: &[TensorNode], params: &Value) -> TensorNode {
    if in_tensors.is_empty() {
        return TensorNode::scalar_empty();
    }
    let axis = params
        .get("dimension")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let mut out_shape = in_tensors[0].shape.clone();
    let mut total_axis_size = 0;
    for t in in_tensors {
        if axis < t.shape.len() {
            total_axis_size += t.shape[axis];
        }
    }
    if axis < out_shape.len() {
        out_shape[axis] = total_axis_size;
    }

    let mut out_elements = Vec::new();
    for t in in_tensors {
        out_elements.extend(t.elements.clone());
    }
    TensorNode::new(out_elements, out_shape)
}

/// Evaluates stack primitive (stacking tensors along a new dimension).
pub fn eval_stack(in_tensors: &[TensorNode], params: &Value) -> TensorNode {
    eval_concatenate(in_tensors, params)
}

/// Evaluates rev primitive (reversing tensor along dimensions).
pub fn eval_rev(a: &TensorNode, _params: &Value) -> TensorNode {
    let mut out_elements = a.elements.clone();
    out_elements.reverse();
    TensorNode::new(out_elements, a.shape.clone())
}

/// Evaluates pad primitive (padding tensor edges).
pub fn eval_pad(operand: &TensorNode, padding_value: Option<&TensorNode>) -> TensorNode {
    let mut out_elements = operand.elements.clone();
    if let Some(pad_val) = padding_value
        && let Some(pad_node) = pad_val.elements.first()
    {
        for elem in &mut out_elements {
            if !pad_node.d1.is_empty() {
                elem.d1 = union_u32(&elem.d1, &pad_node.d1);
            }
        }
    }
    TensorNode::new(out_elements, operand.shape.clone())
}

/// Evaluates dynamic_slice primitive.
pub fn eval_dynamic_slice(operand: &TensorNode, params: &Value) -> TensorNode {
    eval_slice(operand, params)
}

/// Evaluates dynamic_update_slice primitive.
pub fn eval_dynamic_update_slice(
    in_tensors: &[TensorNode],
    acc: &mut CouplingAccumulator,
) -> TensorNode {
    eval_scatter("scatter", in_tensors, acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use smallvec::smallvec;

    fn make_node(d1_val: u32) -> DependencyNode {
        DependencyNode {
            d1: smallvec![d1_val],
        }
    }

    #[test]
    fn test_eval_gather_2d_row_indexing() {
        // Create 3x2 matrix:
        // Row 0: [0, 1]
        // Row 1: [2, 3]
        // Row 2: [4, 5]
        let elements: Vec<DependencyNode> = (0..6).map(make_node).collect();
        let operand = TensorNode::new(elements, vec![3, 2]);

        // start_indices shape: [2, 1] (picking 2 rows)
        let indices = TensorNode::new(vec![DependencyNode::empty(); 2], vec![2, 1]);

        let params = serde_json::json!({
            "slice_sizes": [1, 2],
            "dimension_numbers": {
                "offset_dims": [1],
                "collapsed_slice_dims": [0],
                "start_index_map": [0]
            }
        });

        let gathered = eval_gather(&operand, &indices, &params);

        // Output shape should be [2, 2]
        assert_eq!(gathered.shape, vec![2, 2]);

        // Out[0, 0] depends on row 0 col 0 -> [0]
        assert_eq!(gathered.elements[0].d1.as_slice(), &[0]);
        // Out[0, 1] depends on row 0 col 1 -> [1]
        assert_eq!(gathered.elements[1].d1.as_slice(), &[1]);
        // Out[1, 0] depends on row 1 col 0 -> [2]
        assert_eq!(gathered.elements[2].d1.as_slice(), &[2]);
    }

    #[test]
    fn test_eval_slice_null_strides() {
        let elements: Vec<DependencyNode> = (0..6).map(make_node).collect();
        let operand = TensorNode::new(elements, vec![3, 2]);

        // params with null strides
        let params = serde_json::json!({
            "start_indices": [1, 0],
            "limit_indices": [3, 2],
            "strides": null
        });

        let sliced = eval_slice(&operand, &params);
        assert_eq!(sliced.shape, vec![2, 2]);
        assert_eq!(sliced.elements.len(), 4);
    }

    #[test]
    fn test_eval_scatter_mul_nonlinear() {
        let op_node = DependencyNode::singleton(0);
        let up_node = DependencyNode::singleton(1);

        let operand = TensorNode::new(vec![op_node], vec![1]);
        let indices = TensorNode::new(vec![DependencyNode::empty()], vec![1]);
        let updates = TensorNode::new(vec![up_node], vec![1]);

        let mut acc = CouplingAccumulator::new();
        let out = eval_scatter("scatter-mul", &[operand, indices, updates], &mut acc);

        assert_eq!(out.elements[0].d1.as_slice(), &[0, 1]);
        let (rows, cols) = acc.finalize(false);
        assert_eq!(rows, vec![0]);
        assert_eq!(cols, vec![1]);
    }
}
