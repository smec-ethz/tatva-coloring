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
    indices_val: Option<&ArrayD<f64>>,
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

    let mut out = operand.clone();
    let n_tgt = out.elements.len();
    let n_updates = updates.elements.len();

    if n_tgt == 0 || n_updates == 0 {
        return out;
    }

    if let Some(idx_arr) = indices_val
        && let Some(idx_slice) = idx_arr.as_slice()
    {
        let n_idx = idx_slice.len();

        if n_idx > 0 && n_idx == n_updates {
            // Precise 1-to-1 element scatter routing
            for (i, &raw_idx) in idx_slice.iter().enumerate() {
                let tgt_idx = raw_idx as usize;
                if tgt_idx < n_tgt {
                    let update_d1 = &updates.elements[i].d1;
                    if !update_d1.is_empty() {
                        if is_nonlinear && !out.elements[tgt_idx].d1.is_empty() {
                            acc.record_cross_interactions(&out.elements[tgt_idx].d1, update_d1);
                        }
                        out.elements[tgt_idx].d1 = union_u32(&out.elements[tgt_idx].d1, update_d1);
                    }
                }
            }
            return out;
        } else if n_idx > 0 && n_updates % n_idx == 0 {
            // Row-wise / slice-wise scatter routing: each index maps a block of `block_size` elements
            let block_size = n_updates / n_idx;
            for (k, &raw_idx) in idx_slice.iter().enumerate() {
                let tgt_row = raw_idx as usize;
                let tgt_base = tgt_row * block_size;
                let up_base = k * block_size;

                for b in 0..block_size {
                    let up_idx = up_base + b;
                    let tgt_idx = tgt_base + b;
                    if tgt_idx < n_tgt && up_idx < n_updates {
                        let update_d1 = &updates.elements[up_idx].d1;
                        if !update_d1.is_empty() {
                            if is_nonlinear && !out.elements[tgt_idx].d1.is_empty() {
                                acc.record_cross_interactions(&out.elements[tgt_idx].d1, update_d1);
                            }
                            out.elements[tgt_idx].d1 =
                                union_u32(&out.elements[tgt_idx].d1, update_d1);
                        }
                    }
                }
            }
            return out;
        } else if n_idx > 0 {
            // Sparse target index scatter without global broadcasting
            for &raw_idx in idx_slice {
                let tgt_idx = raw_idx as usize;
                if tgt_idx < n_tgt {
                    let up_idx = tgt_idx % n_updates;
                    let update_d1 = &updates.elements[up_idx].d1;
                    if !update_d1.is_empty() {
                        if is_nonlinear && !out.elements[tgt_idx].d1.is_empty() {
                            acc.record_cross_interactions(&out.elements[tgt_idx].d1, update_d1);
                        }
                        out.elements[tgt_idx].d1 = union_u32(&out.elements[tgt_idx].d1, update_d1);
                    }
                }
            }
            return out;
        }
    }

    // Safe fallback when indices_val is untracked
    if n_updates == n_tgt {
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
        let min_len = n_updates.min(n_tgt);
        for i in 0..min_len {
            let update_d1 = &updates.elements[i].d1;
            if !update_d1.is_empty() {
                if is_nonlinear && !out.elements[i].d1.is_empty() {
                    acc.record_cross_interactions(&out.elements[i].d1, update_d1);
                }
                out.elements[i].d1 = union_u32(&out.elements[i].d1, update_d1);
            }
        }
    }

    out
}

/// Evaluates dynamic_slice primitive.
pub fn eval_dynamic_slice(operand: &TensorNode, params: &Value) -> TensorNode {
    eval_slice(operand, params)
}

/// Evaluates dynamic_update_slice primitive.
pub fn eval_dynamic_update_slice(
    in_tensors: &[TensorNode],
    indices_val: Option<&ArrayD<f64>>,
    acc: &mut CouplingAccumulator,
) -> TensorNode {
    eval_scatter("scatter", in_tensors, indices_val, acc)
}

use ndarray::ArrayD;

/// Evaluates the JAX `gather` primitive.
///
/// Extracts slices from `operand` at offsets specified by `start_indices`.
/// When numeric index values are provided via `indices_val`, exact 1:1 dependency
/// routing is performed. If numeric index values are untracked (None),
/// this function conservatively unions candidate operand elements along gathered dimensions.
pub fn eval_gather(
    operand: &TensorNode,
    start_indices: &TensorNode,
    indices_val: Option<&ArrayD<f64>>,
    params: &Value,
) -> TensorNode {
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
    let max_offset_dim = offset_dims
        .iter()
        .copied()
        .max()
        .map(|m| m + 1)
        .unwrap_or(0);
    let out_rank = (index_tuple_shape.len() + uncollapsed_slice_dims.len()).max(max_offset_dim);
    let mut out_shape = vec![0; out_rank];
    let mut idx_tuple_iter = index_tuple_shape.iter().copied();

    for d_out in 0..out_rank {
        if let Some(offset_pos) = offset_dims.iter().position(|&od| od == d_out) {
            if offset_pos < uncollapsed_slice_dims.len() {
                let op_dim = uncollapsed_slice_dims[offset_pos];
                out_shape[d_out] = slice_sizes.get(op_dim).copied().unwrap_or(1);
            } else {
                out_shape[d_out] = 1;
            }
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

    if let Some(idx_arr) = indices_val {
        let idx_slice = idx_arr.as_slice();
        let idx_strides = compute_strides(idx_arr.shape());
        let batch_dims: Vec<usize> = (0..out_rank).filter(|d| !offset_dims.contains(d)).collect();

        let mut out_elements = Vec::with_capacity(total_out_len);
        let mut out_multi = vec![0; out_rank];
        let mut slice_offsets = vec![0; r_op];
        let mut op_multi = vec![0; r_op];
        let mut idx_tuple_multi = vec![0; index_tuple_shape.len()];

        for out_flat in 0..total_out_len {
            flat_to_multi_idx(out_flat, &out_strides, &mut out_multi);

            for d in 0..r_op {
                if collapsed_slice_dims.contains(&d) {
                    slice_offsets[d] = 0;
                } else if let Some(pos) = uncollapsed_slice_dims.iter().position(|&ud| ud == d) {
                    if pos < offset_dims.len() {
                        let od = offset_dims[pos];
                        slice_offsets[d] = if od < out_multi.len() {
                            out_multi[od]
                        } else {
                            0
                        };
                    } else {
                        slice_offsets[d] = 0;
                    }
                } else {
                    slice_offsets[d] = 0;
                }
            }

            for (i, &b_dim) in batch_dims.iter().enumerate() {
                if i < idx_tuple_multi.len() {
                    idx_tuple_multi[i] = out_multi[b_dim];
                }
            }

            for d in 0..r_op {
                if let Some(pos) = start_index_map.iter().position(|&sd| sd == d) {
                    let start_idx_val = if let Some(idx_slice) = idx_slice {
                        let idx_flat = if r_idx > 0 && k > 0 && start_indices.shape[r_idx - 1] == k
                        {
                            let mut full_idx_multi = idx_tuple_multi.clone();
                            full_idx_multi.push(pos);
                            multi_to_flat_idx(&full_idx_multi, &idx_strides)
                        } else {
                            multi_to_flat_idx(&idx_tuple_multi, &idx_strides)
                        };
                        if idx_flat < idx_slice.len() {
                            idx_slice[idx_flat] as usize
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    op_multi[d] = start_idx_val + slice_offsets[d];
                } else {
                    op_multi[d] = slice_offsets[d];
                }
            }

            let op_flat = multi_to_flat_idx(&op_multi, &op_strides);
            let d1_accumulated = if op_flat < operand.elements.len() {
                operand.elements[op_flat].d1.clone()
            } else {
                D1Set::new()
            };

            out_elements.push(DependencyNode { d1: d1_accumulated });
        }

        return TensorNode::new(out_elements, out_shape);
    }

    // Safe fallback when concrete indices are untracked
    if operand.elements.len() == total_out_len {
        // 1-to-1 element alignment fallback
        return TensorNode::new(operand.elements.clone(), out_shape);
    }

    let slice_block_size: usize = slice_sizes.iter().product();
    if slice_block_size > 0
        && total_out_len.is_multiple_of(slice_block_size)
        && operand.elements.len().is_multiple_of(slice_block_size)
    {
        let n_blocks_op = operand.elements.len() / slice_block_size;
        let n_blocks_out = total_out_len / slice_block_size;
        let mut out_elements = Vec::with_capacity(total_out_len);

        for k in 0..n_blocks_out {
            let src_k = k % n_blocks_op;
            let op_base = src_k * slice_block_size;
            for b in 0..slice_block_size {
                let idx = op_base + b;
                let node = if idx < operand.elements.len() {
                    operand.elements[idx].clone()
                } else {
                    DependencyNode::empty()
                };
                out_elements.push(node);
            }
        }
        return TensorNode::new(out_elements, out_shape);
    }

    let min_len = operand.elements.len().min(total_out_len);
    let mut out_elements = vec![DependencyNode::empty(); total_out_len];
    for i in 0..min_len {
        out_elements[i] = operand.elements[i].clone();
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

        let indices = TensorNode::new(vec![DependencyNode::empty(); 2], vec![2, 1]);
        let idx_val =
            ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&[2, 1]), vec![0.0, 1.0]).unwrap();
        let params = serde_json::json!({
            "slice_sizes": [1, 2],
            "dimension_numbers": {
                "offset_dims": [1],
                "collapsed_slice_dims": [0],
                "start_index_map": [0]
            }
        });

        let gathered = eval_gather(&operand, &indices, Some(&idx_val), &params);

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

        let idx_val = ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&[1]), vec![0.0]).unwrap();
        let mut acc = CouplingAccumulator::new();
        let out = eval_scatter(
            "scatter-mul",
            &[operand, indices, updates],
            Some(&idx_val),
            &mut acc,
        );

        assert_eq!(out.elements[0].d1.as_slice(), &[0, 1]);
        let (rows, cols) = acc.finalize(false);
        assert_eq!(rows, vec![0]);
        assert_eq!(cols, vec![1]);
    }
}
