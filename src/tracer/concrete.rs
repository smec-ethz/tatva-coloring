use ndarray::{ArrayD, IxDyn};
use serde_json::Value;

use crate::tracer::primitives::parse_usize_array;
use crate::tracer::tensor::{compute_strides, flat_to_multi_idx, multi_to_flat_idx};

/// Computes broadcast shape according to standard NumPy rules.
pub fn broadcast_shapes(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let max_rank = a.len().max(b.len());
    let mut out_shape = vec![0; max_rank];

    let a_offset = max_rank - a.len();
    let b_offset = max_rank - b.len();

    for i in 0..max_rank {
        let dim_a = if i >= a_offset { a[i - a_offset] } else { 1 };
        let dim_b = if i >= b_offset { b[i - b_offset] } else { 1 };

        if dim_a == dim_b {
            out_shape[i] = dim_a;
        } else if dim_a == 1 {
            out_shape[i] = dim_b;
        } else if dim_b == 1 {
            out_shape[i] = dim_a;
        } else {
            return None;
        }
    }

    Some(out_shape)
}

pub fn broadcast_binary_concrete<F>(a: &ArrayD<f64>, b: &ArrayD<f64>, op: F) -> Option<ArrayD<f64>>
where
    F: Fn(f64, f64) -> f64,
{
    if a.shape() == b.shape() {
        let res: Vec<f64> = a.iter().zip(b.iter()).map(|(&x, &y)| op(x, y)).collect();
        ArrayD::from_shape_vec(IxDyn(a.shape()), res).ok()
    } else if a.len() == 1 {
        let x = *a.iter().next()?;
        let res: Vec<f64> = b.iter().map(|&y| op(x, y)).collect();
        ArrayD::from_shape_vec(IxDyn(b.shape()), res).ok()
    } else if b.len() == 1 {
        let y = *b.iter().next()?;
        let res: Vec<f64> = a.iter().map(|&x| op(x, y)).collect();
        ArrayD::from_shape_vec(IxDyn(a.shape()), res).ok()
    } else {
        let out_shape = broadcast_shapes(a.shape(), b.shape())?;
        let total_len: usize = out_shape.iter().product();
        let a_strides = compute_strides(a.shape());
        let b_strides = compute_strides(b.shape());
        let out_strides = compute_strides(&out_shape);

        let mut out_data = Vec::with_capacity(total_len);
        let mut out_multi = vec![0; out_shape.len()];
        let mut a_multi = vec![0; a.ndim()];
        let mut b_multi = vec![0; b.ndim()];

        let a_offset = out_shape.len() - a.ndim();
        let b_offset = out_shape.len() - b.ndim();

        let a_slice = a.as_slice()?;
        let b_slice = b.as_slice()?;

        for out_flat in 0..total_len {
            flat_to_multi_idx(out_flat, &out_strides, &mut out_multi);

            for i in 0..a.ndim() {
                let out_dim = i + a_offset;
                a_multi[i] = if a.shape()[i] == 1 {
                    0
                } else {
                    out_multi[out_dim]
                };
            }
            for i in 0..b.ndim() {
                let out_dim = i + b_offset;
                b_multi[i] = if b.shape()[i] == 1 {
                    0
                } else {
                    out_multi[out_dim]
                };
            }

            let a_flat = multi_to_flat_idx(&a_multi, &a_strides);
            let b_flat = multi_to_flat_idx(&b_multi, &b_strides);

            out_data.push(op(a_slice[a_flat], b_slice[b_flat]));
        }

        ArrayD::from_shape_vec(IxDyn(&out_shape), out_data).ok()
    }
}

pub fn try_concrete_eval(
    primitive: &str,
    in_vals: &[Option<ArrayD<f64>>],
    params: &Value,
) -> Option<ArrayD<f64>> {
    if in_vals.iter().any(|v| v.is_none()) {
        return None;
    }
    let vals: Vec<&ArrayD<f64>> = in_vals.iter().map(|v| v.as_ref().unwrap()).collect();

    match primitive {
        "add" => broadcast_binary_concrete(vals[0], vals[1], |x, y| x + y),
        "sub" => broadcast_binary_concrete(vals[0], vals[1], |x, y| x - y),
        "mul" => broadcast_binary_concrete(vals[0], vals[1], |x, y| x * y),
        "div" => broadcast_binary_concrete(vals[0], vals[1], |x, y| x / y),
        "neg" => Some(vals[0].mapv(|x| -x)),
        "abs" => Some(vals[0].mapv(|x| x.abs())),
        "lt" => broadcast_binary_concrete(vals[0], vals[1], |x, y| if x < y { 1.0 } else { 0.0 }),
        "le" => broadcast_binary_concrete(vals[0], vals[1], |x, y| if x <= y { 1.0 } else { 0.0 }),
        "gt" => broadcast_binary_concrete(vals[0], vals[1], |x, y| if x > y { 1.0 } else { 0.0 }),
        "ge" => broadcast_binary_concrete(vals[0], vals[1], |x, y| if x >= y { 1.0 } else { 0.0 }),
        "eq" => broadcast_binary_concrete(vals[0], vals[1], |x, y| if x == y { 1.0 } else { 0.0 }),
        "ne" => broadcast_binary_concrete(vals[0], vals[1], |x, y| if x != y { 1.0 } else { 0.0 }),
        "min" => broadcast_binary_concrete(vals[0], vals[1], |x, y| x.min(y)),
        "max" => broadcast_binary_concrete(vals[0], vals[1], |x, y| x.max(y)),
        "floor" => Some(vals[0].mapv(|x| x.floor())),
        "ceil" => Some(vals[0].mapv(|x| x.ceil())),
        "round" => Some(vals[0].mapv(|x| x.round())),
        "integer_pow" => {
            let y = params.get("y").and_then(|v| v.as_i64()).unwrap_or(1);
            Some(vals[0].mapv(|x| x.powi(y as i32)))
        }
        "convert_element_type" => Some(vals[0].clone()),
        "reshape" => {
            let new_sizes = parse_usize_array(&params["new_sizes"]);
            vals[0]
                .clone()
                .into_shape_with_order(IxDyn(&new_sizes))
                .ok()
        }
        "transpose" => {
            let perm = parse_usize_array(&params["permutation"]);
            Some(vals[0].clone().permuted_axes(perm))
        }
        "squeeze" => {
            let dims = parse_usize_array(&params["dimensions"]);
            let out_shape: Vec<usize> = vals[0]
                .shape()
                .iter()
                .enumerate()
                .filter(|(idx, _)| !dims.contains(idx))
                .map(|(_, &sz)| sz)
                .collect();
            vals[0]
                .clone()
                .into_shape_with_order(IxDyn(&out_shape))
                .ok()
        }
        "slice" => {
            let ndim = vals[0].ndim();
            let start = parse_usize_array(&params["start_indices"]);
            let limit = parse_usize_array(&params["limit_indices"]);
            let strides = parse_usize_array(&params["strides"]);

            let start_b = if start.len() == ndim {
                start
            } else {
                vec![0; ndim]
            };
            let limit_b = if limit.len() == ndim {
                limit
            } else {
                vals[0].shape().to_vec()
            };
            let stride_b = if strides.len() == ndim {
                strides
            } else {
                vec![1; ndim]
            };

            let out_shape: Vec<usize> = start_b
                .iter()
                .zip(&limit_b)
                .zip(&stride_b)
                .map(|((&s, &l), &st)| (l - s).div_ceil(st))
                .collect();
            let total_len: usize = out_shape.iter().product();

            let in_strides = compute_strides(vals[0].shape());
            let out_strides = compute_strides(&out_shape);

            let mut out_data = Vec::with_capacity(total_len);
            let mut out_multi = vec![0; out_shape.len()];
            let mut in_multi = vec![0; ndim];
            let val_slice = vals[0].as_slice()?;

            for out_flat in 0..total_len {
                flat_to_multi_idx(out_flat, &out_strides, &mut out_multi);
                for d in 0..ndim {
                    in_multi[d] = start_b[d] + out_multi[d] * stride_b[d];
                }
                let in_flat = multi_to_flat_idx(&in_multi, &in_strides);
                out_data.push(val_slice[in_flat]);
            }
            ArrayD::from_shape_vec(IxDyn(&out_shape), out_data).ok()
        }
        "concatenate" => {
            let axis = params
                .get("dimension")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let views: Vec<_> = vals.iter().map(|v| v.view()).collect();
            ndarray::concatenate(ndarray::Axis(axis), &views).ok()
        }
        "iota" => {
            let shape = parse_usize_array(&params["shape"]);
            let dim = params
                .get("dimension")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let total_len: usize = shape.iter().product();
            let out_strides = compute_strides(&shape);
            let mut out_data = Vec::with_capacity(total_len);
            let mut out_multi = vec![0; shape.len()];
            for out_flat in 0..total_len {
                flat_to_multi_idx(out_flat, &out_strides, &mut out_multi);
                let val = if dim < out_multi.len() {
                    out_multi[dim] as f64
                } else {
                    0.0
                };
                out_data.push(val);
            }
            ArrayD::from_shape_vec(IxDyn(&shape), out_data).ok()
        }
        "broadcast_in_dim" => {
            let target_shape = parse_usize_array(&params["shape"]);
            let bdims = parse_usize_array(&params["broadcast_dimensions"]);
            let total_len: usize = target_shape.iter().product();
            let in_strides = compute_strides(vals[0].shape());
            let out_strides = compute_strides(&target_shape);
            let mut out_data = Vec::with_capacity(total_len);
            let mut out_multi = vec![0; target_shape.len()];
            let mut in_multi = vec![0; vals[0].ndim()];
            let val_slice = vals[0].as_slice()?;
            for out_flat in 0..total_len {
                flat_to_multi_idx(out_flat, &out_strides, &mut out_multi);
                for (in_dim, &target_dim) in bdims.iter().enumerate() {
                    in_multi[in_dim] = if vals[0].shape()[in_dim] == 1 {
                        0
                    } else {
                        out_multi[target_dim]
                    };
                }
                let in_flat = multi_to_flat_idx(&in_multi, &in_strides);
                out_data.push(val_slice[in_flat]);
            }
            ArrayD::from_shape_vec(IxDyn(&target_shape), out_data).ok()
        }
        "select_n" => {
            if vals.len() < 2 {
                return None;
            }
            let cond = vals[0];
            let cases = &vals[1..];
            if cases.len() == 1 {
                return Some(cases[0].clone());
            }
            let res: Vec<f64> = cond
                .iter()
                .zip(cases[0].iter())
                .zip(cases[1].iter())
                .map(|((&c, &case0), &case1)| if c != 0.0 { case1 } else { case0 })
                .collect();
            ArrayD::from_shape_vec(IxDyn(cases[0].shape()), res).ok()
        }
        "gather" => {
            if vals.len() < 2 {
                return None;
            }
            eval_concrete_gather(vals[0], vals[1], params)
        }
        _ => None,
    }
}

pub fn eval_concrete_gather(
    operand: &ArrayD<f64>,
    start_indices: &ArrayD<f64>,
    params: &Value,
) -> Option<ArrayD<f64>> {
    let slice_sizes = parse_usize_array(&params["slice_sizes"]);
    let dnums = &params["dimension_numbers"];
    let (offset_dims, collapsed_slice_dims, start_index_map) = if dnums.is_array() {
        let arr = dnums.as_array()?;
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
    let r_idx = start_indices.ndim();
    let k = start_index_map.len();
    let index_tuple_shape: &[usize] = if r_idx > 0 && k > 0 && start_indices.shape()[r_idx - 1] == k
    {
        &start_indices.shape()[..r_idx - 1]
    } else {
        start_indices.shape()
    };

    let uncollapsed_slice_dims: Vec<usize> = (0..r_op)
        .filter(|d| !collapsed_slice_dims.contains(d))
        .collect();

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
    let op_strides = compute_strides(operand.shape());
    let idx_strides = compute_strides(start_indices.shape());
    let batch_dims: Vec<usize> = (0..out_rank).filter(|d| !offset_dims.contains(d)).collect();

    let idx_slice = start_indices.as_slice()?;
    let op_slice = operand.as_slice()?;

    let mut out_data = Vec::with_capacity(total_out_len);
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
                let idx_flat = if r_idx > 0 && k > 0 && start_indices.shape()[r_idx - 1] == k {
                    let mut full_idx_multi = idx_tuple_multi.clone();
                    full_idx_multi.push(pos);
                    multi_to_flat_idx(&full_idx_multi, &idx_strides)
                } else {
                    multi_to_flat_idx(&idx_tuple_multi, &idx_strides)
                };
                let start_idx_val = if idx_flat < idx_slice.len() {
                    idx_slice[idx_flat] as usize
                } else {
                    0
                };
                op_multi[d] = start_idx_val + slice_offsets[d];
            } else {
                op_multi[d] = slice_offsets[d];
            }
        }

        let op_flat = multi_to_flat_idx(&op_multi, &op_strides);
        let val = if op_flat < op_slice.len() {
            op_slice[op_flat]
        } else {
            0.0
        };
        out_data.push(val);
    }

    ArrayD::from_shape_vec(IxDyn(&out_shape), out_data).ok()
}
