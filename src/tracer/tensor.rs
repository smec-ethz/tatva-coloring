use crate::tracer::sets::DependencyNode;

#[derive(Debug, Clone)]
pub struct TensorNode {
    pub elements: Vec<DependencyNode>,
    pub shape: Vec<usize>,
}

impl TensorNode {
    pub fn new(elements: Vec<DependencyNode>, shape: Vec<usize>) -> Self {
        let expected_len: usize = if shape.is_empty() {
            1
        } else {
            shape.iter().product()
        };
        debug_assert_eq!(
            elements.len(),
            expected_len,
            "Element buffer length ({}) does not match shape {:?} (expected {})",
            elements.len(),
            shape,
            expected_len
        );
        Self { elements, shape }
    }

    /// Creates a TensorNode with zero dependencies for a given shape.
    pub fn empty(shape: Vec<usize>) -> Self {
        let total_len: usize = if shape.is_empty() {
            1
        } else {
            shape.iter().product()
        };
        Self {
            elements: vec![DependencyNode::default(); total_len],
            shape,
        }
    }

    /// Creates a 0D scalar TensorNode with zero dependencies (used for constant literals).
    pub fn scalar_empty() -> Self {
        Self {
            elements: vec![DependencyNode::default()],
            shape: vec![],
        }
    }

    /// Creates a 0D scalar TensorNode wrapping a specific DependencyNode.
    pub fn scalar(node: DependencyNode) -> Self {
        Self {
            elements: vec![node],
            shape: vec![],
        }
    }

    /// Returns the total number of elements in the flat buffer.
    pub fn len(&self) -> usize {
        self.elements.len()
    }

    /// Returns true if the element buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.elements.is_empty()
    }

    /// Returns the number of dimensions (rank) of the tensor.
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    // =========================================================================
    // Layout & Spatial Transformations
    // =========================================================================

    /// Reshapes the tensor to a new logical shape.
    ///
    /// Since memory is row-major, reshaping preserves the flat buffer order
    /// and only updates shape metadata.
    pub fn reshape(&self, new_shape: Vec<usize>) -> Self {
        let new_len: usize = if new_shape.is_empty() {
            1
        } else {
            new_shape.iter().product()
        };
        assert_eq!(
            self.elements.len(),
            new_len,
            "Cannot reshape tensor of size {} into shape {:?} (total {})",
            self.elements.len(),
            new_shape,
            new_len
        );

        Self {
            elements: self.elements.clone(),
            shape: new_shape,
        }
    }

    /// Permutes tensor axes according to `permutation`.
    ///
    /// For example, 2D matrix transpose uses `permutation = [1, 0]`.
    pub fn transpose(&self, permutation: &[usize]) -> Self {
        assert_eq!(
            permutation.len(),
            self.ndim(),
            "Permutation rank {} does not match tensor rank {}",
            permutation.len(),
            self.ndim()
        );

        let out_shape: Vec<usize> = permutation.iter().map(|&d| self.shape[d]).collect();
        let total_len: usize = if out_shape.is_empty() {
            1
        } else {
            out_shape.iter().product()
        };

        let in_strides = compute_strides(&self.shape);
        let out_strides = compute_strides(&out_shape);

        let mut out_elements = vec![DependencyNode::default(); total_len];
        let mut in_multi = vec![0; self.ndim()];
        let mut out_multi = vec![0; self.ndim()];

        for (in_flat, node) in self.elements.iter().enumerate() {
            // 1. Convert input flat index to multi-index
            flat_to_multi_idx(in_flat, &in_strides, &mut in_multi);

            // 2. Permute multi-index axes
            for (out_dim, &in_dim) in permutation.iter().enumerate() {
                out_multi[out_dim] = in_multi[in_dim];
            }

            // 3. Map back to output flat index and place node
            let out_flat = multi_to_flat_idx(&out_multi, &out_strides);
            out_elements[out_flat] = node.clone();
        }

        Self {
            elements: out_elements,
            shape: out_shape,
        }
    }

    /// Evaluates JAX's `broadcast_in_dim` primitive.
    ///
    /// Expands the input tensor to `target_shape`, mapping input dimensions to
    /// target dimensions specified by `broadcast_dimensions`.
    pub fn broadcast_in_dim(&self, target_shape: &[usize], broadcast_dimensions: &[usize]) -> Self {
        assert_eq!(
            broadcast_dimensions.len(),
            self.ndim(),
            "broadcast_dimensions length ({}) must match input rank ({})",
            broadcast_dimensions.len(),
            self.ndim()
        );

        let total_out_len: usize = if target_shape.is_empty() {
            1
        } else {
            target_shape.iter().product()
        };
        let in_strides = compute_strides(&self.shape);
        let out_strides = compute_strides(target_shape);

        let mut out_elements = Vec::with_capacity(total_out_len);
        let mut out_multi = vec![0; target_shape.len()];
        let mut in_multi = vec![0; self.ndim()];

        for out_flat in 0..total_out_len {
            flat_to_multi_idx(out_flat, &out_strides, &mut out_multi);

            // Map target multi-index back to source input multi-index
            for (in_dim, &target_dim) in broadcast_dimensions.iter().enumerate() {
                if self.shape[in_dim] == 1 {
                    // Dimension was size 1, broadcast index 0
                    in_multi[in_dim] = 0;
                } else {
                    in_multi[in_dim] = out_multi[target_dim];
                }
            }

            let in_flat = multi_to_flat_idx(&in_multi, &in_strides);
            out_elements.push(self.elements[in_flat].clone());
        }

        Self {
            elements: out_elements,
            shape: target_shape.to_vec(),
        }
    }

    /// Extracts a hyper-rectangular slice from the tensor.
    pub fn slice(
        &self,
        start_indices: &[usize],
        limit_indices: &[usize],
        strides: &[usize],
    ) -> Self {
        assert_eq!(start_indices.len(), self.ndim());
        assert_eq!(limit_indices.len(), self.ndim());
        assert_eq!(strides.len(), self.ndim());

        let out_shape: Vec<usize> = start_indices
            .iter()
            .zip(limit_indices)
            .zip(strides)
            .map(|((&start, &limit), &stride)| {
                assert!(limit >= start, "Limit index must be >= start index");
                assert!(stride > 0, "Stride must be > 0");
                (limit - start).div_ceil(stride)
            })
            .collect();

        let total_out_len: usize = if out_shape.is_empty() {
            1
        } else {
            out_shape.iter().product()
        };
        let in_strides = compute_strides(&self.shape);
        let out_strides = compute_strides(&out_shape);

        let mut out_elements = Vec::with_capacity(total_out_len);
        let mut out_multi = vec![0; out_shape.len()];
        let mut in_multi = vec![0; self.ndim()];

        for out_flat in 0..total_out_len {
            flat_to_multi_idx(out_flat, &out_strides, &mut out_multi);

            for d in 0..self.ndim() {
                in_multi[d] = start_indices[d] + out_multi[d] * strides[d];
            }

            let in_flat = multi_to_flat_idx(&in_multi, &in_strides);
            out_elements.push(self.elements[in_flat].clone());
        }

        Self {
            elements: out_elements,
            shape: out_shape,
        }
    }
}

/// Computes row-major (C-contiguous) strides for a given shape.
pub fn compute_strides(shape: &[usize]) -> Vec<usize> {
    if shape.is_empty() {
        return Vec::new();
    }
    let mut strides = vec![1; shape.len()];
    for i in (0..shape.len() - 1).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// Converts a 1D flat buffer index into a multi-dimensional index array in-place.
pub fn flat_to_multi_idx(mut flat: usize, strides: &[usize], multi: &mut [usize]) {
    for (i, &stride) in strides.iter().enumerate() {
        multi[i] = flat / stride;
        flat %= stride;
    }
}

/// Converts a multi-dimensional index array into a 1D flat buffer index.
pub fn multi_to_flat_idx(multi: &[usize], strides: &[usize]) -> usize {
    multi.iter().zip(strides).map(|(&m, &s)| m * s).sum()
}
