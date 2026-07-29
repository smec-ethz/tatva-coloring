use crate::tracer::accumulator::CouplingAccumulator;
use crate::tracer::sets::{DependencyNode, union_u32};
use crate::tracer::tensor::{TensorNode, compute_strides, flat_to_multi_idx, multi_to_flat_idx};

// =============================================================================
// Primitive Evaluators
// =============================================================================

/// Evaluates linear binary elementwise ops (add, sub).
pub fn eval_linear_binary(a: &TensorNode, b: &TensorNode) -> TensorNode {
    broadcast_binary_apply(a, b, |na, nb| DependencyNode {
        d1: union_u32(&na.d1, &nb.d1),
    })
}

/// Evaluates non-linear multiplication (u1 * u2, u * p, etc.).
pub fn eval_mul(a: &TensorNode, b: &TensorNode, acc: &mut CouplingAccumulator) -> TensorNode {
    broadcast_binary_apply(a, b, |na, nb| {
        if !na.d1.is_empty() && !nb.d1.is_empty() {
            acc.record_cross_interactions(&na.d1, &nb.d1);
        }
        DependencyNode {
            d1: union_u32(&na.d1, &nb.d1),
        }
    })
}

/// Evaluates non-linear division (a / b).
pub fn eval_div(a: &TensorNode, b: &TensorNode, acc: &mut CouplingAccumulator) -> TensorNode {
    broadcast_binary_apply(a, b, |na, nb| {
        if !na.d1.is_empty() && !nb.d1.is_empty() {
            acc.record_cross_interactions(&na.d1, &nb.d1);
        }
        if !nb.d1.is_empty() {
            acc.record_self_interactions(&nb.d1);
            if !na.d1.is_empty() {
                acc.record_self_interactions(&na.d1);
            }
        }
        DependencyNode {
            d1: union_u32(&na.d1, &nb.d1),
        }
    })
}

/// Evaluates non-linear power (a ^ b).
pub fn eval_pow(a: &TensorNode, b: &TensorNode, acc: &mut CouplingAccumulator) -> TensorNode {
    broadcast_binary_apply(a, b, |na, nb| {
        if !na.d1.is_empty() {
            acc.record_self_interactions(&na.d1);
        }
        if !nb.d1.is_empty() {
            acc.record_self_interactions(&nb.d1);
        }
        if !na.d1.is_empty() && !nb.d1.is_empty() {
            acc.record_cross_interactions(&na.d1, &nb.d1);
        }
        DependencyNode {
            d1: union_u32(&na.d1, &nb.d1),
        }
    })
}

/// Evaluates zero-dependency binary comparison & logical ops (eq, ne, lt, le, gt, ge, and, or, xor).
pub fn eval_zero_dep_binary(a: &TensorNode, b: &TensorNode) -> TensorNode {
    broadcast_binary_apply(a, b, |_na, _nb| DependencyNode::empty())
}

/// Evaluates select_n (multiplexer / conditional choice across candidates).
pub fn eval_select_n(in_tensors: &[TensorNode]) -> TensorNode {
    if in_tensors.len() <= 1 {
        return in_tensors
            .first()
            .cloned()
            .unwrap_or_else(TensorNode::scalar_empty);
    }
    let candidates = &in_tensors[1..];
    if candidates.len() == 1 {
        return candidates[0].clone();
    }

    let mut out = candidates[0].clone();
    for cand in &candidates[1..] {
        out = eval_linear_binary(&out, cand);
    }
    out
}

/// Evaluates general non-linear binary ops (atan2, rem).
pub fn eval_binary_nonlinear_general(
    a: &TensorNode,
    b: &TensorNode,
    acc: &mut CouplingAccumulator,
) -> TensorNode {
    broadcast_binary_apply(a, b, |na, nb| {
        if !na.d1.is_empty() {
            acc.record_self_interactions(&na.d1);
        }
        if !nb.d1.is_empty() {
            acc.record_self_interactions(&nb.d1);
        }
        if !na.d1.is_empty() && !nb.d1.is_empty() {
            acc.record_cross_interactions(&na.d1, &nb.d1);
        }
        DependencyNode {
            d1: union_u32(&na.d1, &nb.d1),
        }
    })
}

/// Evaluates non-linear unary ops (sin, cos, exp, log, sqrt, etc.).
pub fn eval_unary_nonlinear(a: &TensorNode, acc: &mut CouplingAccumulator) -> TensorNode {
    let mut out_elements = Vec::with_capacity(a.len());

    for na in &a.elements {
        if !na.d1.is_empty() {
            acc.record_self_interactions(&na.d1);
        }
        out_elements.push(na.clone());
    }

    TensorNode::new(out_elements, a.shape.clone())
}

/// Evaluates integer_pow primitive.
pub fn eval_integer_pow(a: &TensorNode, y: i64, acc: &mut CouplingAccumulator) -> TensorNode {
    if y >= 2 || y <= -1 {
        for na in &a.elements {
            if !na.d1.is_empty() {
                acc.record_self_interactions(&na.d1);
            }
        }
    }
    a.clone()
}

// =============================================================================
// General Elementwise Broadcasting Engine
// =============================================================================

/// Applies a binary elementwise closure across `a` and `b` with automatic broadcasting.
pub fn broadcast_binary_apply<F>(a: &TensorNode, b: &TensorNode, mut op: F) -> TensorNode
where
    F: FnMut(&DependencyNode, &DependencyNode) -> DependencyNode,
{
    // Fast Path 1: Equal shapes (90%+ of elementwise ops)
    if a.shape == b.shape {
        let elements = a
            .elements
            .iter()
            .zip(&b.elements)
            .map(|(na, nb)| op(na, nb))
            .collect();
        return TensorNode::new(elements, a.shape.clone());
    }

    // Fast Path 2: `b` is a scalar or single element (len == 1)
    if b.len() == 1 {
        let nb = &b.elements[0];
        let elements = a.elements.iter().map(|na| op(na, nb)).collect();
        return TensorNode::new(elements, a.shape.clone());
    }

    // Fast Path 3: `a` is a scalar or single element (len == 1)
    if a.len() == 1 {
        let na = &a.elements[0];
        let elements = b.elements.iter().map(|nb| op(na, nb)).collect();
        return TensorNode::new(elements, b.shape.clone());
    }

    // General NumPy broadcasting for multi-dimensional shapes (e.g. [198, 1] vs [1, 10])
    let out_shape = broadcast_shapes(&a.shape, &b.shape);
    let total_out_len: usize = if out_shape.is_empty() {
        1
    } else {
        out_shape.iter().product()
    };

    let a_strides = compute_strides(&a.shape);
    let b_strides = compute_strides(&b.shape);
    let out_strides = compute_strides(&out_shape);

    let mut out_elements = Vec::with_capacity(total_out_len);
    let mut out_multi = vec![0; out_shape.len()];
    let mut a_multi = vec![0; a.ndim()];
    let mut b_multi = vec![0; b.ndim()];

    let a_offset = out_shape.len() - a.ndim();
    let b_offset = out_shape.len() - b.ndim();

    for out_flat in 0..total_out_len {
        flat_to_multi_idx(out_flat, &out_strides, &mut out_multi);

        for i in 0..a.ndim() {
            let out_dim = i + a_offset;
            a_multi[i] = if a.shape[i] == 1 {
                0
            } else {
                out_multi[out_dim]
            };
        }

        for i in 0..b.ndim() {
            let out_dim = i + b_offset;
            b_multi[i] = if b.shape[i] == 1 {
                0
            } else {
                out_multi[out_dim]
            };
        }

        let a_flat = multi_to_flat_idx(&a_multi, &a_strides);
        let b_flat = multi_to_flat_idx(&b_multi, &b_strides);

        out_elements.push(op(&a.elements[a_flat], &b.elements[b_flat]));
    }

    TensorNode::new(out_elements, out_shape)
}

/// Computes broadcast shape according to standard NumPy rules.
fn broadcast_shapes(a: &[usize], b: &[usize]) -> Vec<usize> {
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
            panic!("Incompatible shapes for broadcasting: {:?} and {:?}", a, b);
        }
    }

    out_shape
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tracer::sets::DependencyNode;

    #[test]
    fn test_eval_zero_dep_binary_eq() {
        let a = TensorNode::new(vec![DependencyNode::singleton(0); 3], vec![1, 3]);
        let b = TensorNode::new(vec![DependencyNode::singleton(1); 6], vec![2, 3]);

        let out = eval_zero_dep_binary(&a, &b);
        assert_eq!(out.shape, vec![2, 3]);
        assert_eq!(out.len(), 6);
        for elem in &out.elements {
            assert!(elem.is_empty());
        }
    }
}
