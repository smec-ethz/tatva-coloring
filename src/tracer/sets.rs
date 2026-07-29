use smallvec::SmallVec;

/// SmallVec buffer for 1st-order dependency sets.
///
/// In physical FEM problems and PDE stencils, individual element dependencies
/// are typically <= 16 DOFs, allowing zero-allocation stack storage for >95% of operations.
pub type D1Set = SmallVec<[u32; 16]>;

/// Represents the 1st-order input dependencies for a single scalar array element.
#[derive(Debug, Clone)]
pub struct DependencyNode {
    /// Sorted, deduplicated global input DOF indices affecting this scalar element.
    pub d1: D1Set,
}

impl DependencyNode {
    /// Creates an empty dependency node (zero dependencies, e.g. for constant literals).
    pub fn empty() -> Self {
        Self { d1: D1Set::new() }
    }

    /// Creates a dependency node with a single input DOF.
    pub fn singleton(dof: u32) -> Self {
        let mut d1 = D1Set::new();
        d1.push(dof);
        Self { d1 }
    }

    /// Returns `true` if this element has no input dependencies.
    pub fn is_empty(&self) -> bool {
        self.d1.is_empty()
    }

    /// Returns `true` if the node depends on the specified global input DOF.
    pub fn contains(&self, dof: u32) -> bool {
        self.d1.binary_search(&dof).is_ok()
    }
}

impl Default for DependencyNode {
    fn default() -> Self {
        Self { d1: D1Set::new() }
    }
}

/// Performs an $O(N + M)$ two-pointer linear merge of two sorted `u32` dependency slices.
///
/// Returns a new sorted `D1Set` containing the deduplicated union of `a` and `b`.
pub fn union_u32(a: &[u32], b: &[u32]) -> D1Set {
    // Fast path for empty inputs
    if a.is_empty() {
        return D1Set::from_slice(b);
    }
    if b.is_empty() {
        return D1Set::from_slice(a);
    }

    let mut result = D1Set::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);

    // Two-pointer merge loop
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                result.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                result.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                result.push(a[i]);
                i += 1;
                j += 1; // Skip duplicate from b
            }
        }
    }

    // Append remaining tail slices
    if i < a.len() {
        result.extend_from_slice(&a[i..]);
    }
    if j < b.len() {
        result.extend_from_slice(&b[j..]);
    }

    result
}

/// Unions multiple sorted `u32` dependency slices into a single sorted `D1Set`.
pub fn union_multiple_u32(slices: &[&[u32]]) -> D1Set {
    let mut result = D1Set::new();
    for slice in slices {
        result = union_u32(&result, slice);
    }
    result
}

/// Packs a symmetric coordinate pair `(i, j)` into a canonical `u64` integer.
///
/// Normalizes such that `min(i, j)` occupies the high 32 bits and `max(i, j)`
/// occupies the low 32 bits, ensuring `(3, 7)` and `(7, 3)` produce the same key.
#[inline]
pub fn pack_pair(i: u32, j: u32) -> u64 {
    let (min_idx, max_idx) = if i <= j { (i, j) } else { (j, i) };
    ((min_idx as u64) << 32) | (max_idx as u64)
}

/// Unpacks a canonical `u64` pair back into a tuple `(i, j)` where `i <= j`.
#[inline]
pub fn unpack_pair(packed: u64) -> (u32, u32) {
    let i = (packed >> 32) as u32;
    let j = (packed & 0xFFFF_FFFF) as u32;
    (i, j)
}
