use ndarray::{ArrayD, IxDyn};

use crate::tracer::jaxpr::{Atom, Jaxpr, VarId};
use crate::tracer::sets::DependencyNode;
use crate::tracer::tensor::TensorNode;

pub struct Environment {
    pub nodes: Vec<Option<TensorNode>>,
    pub values: Vec<Option<ArrayD<f64>>>,
    pub nonlinear: Vec<bool>,
    pub ref_counts: Vec<usize>,
}

impl Environment {
    pub fn from_jaxpr(jaxpr: &Jaxpr) -> Self {
        let mut ref_counts = vec![0; jaxpr.num_total_vars];

        Self::scan_ref_counts(jaxpr, &mut ref_counts);

        Self {
            nodes: vec![None; jaxpr.num_total_vars],
            values: vec![None; jaxpr.num_total_vars],
            nonlinear: vec![false; jaxpr.num_total_vars],
            ref_counts,
        }
    }

    /// Initializes input tensors for JAXPR execution:
    /// - invars[0] (u): Active field variables, seeded with singleton DOFs [0, 1, ..., N-1].
    /// - invars[1..] (params): Inactive parameters, seeded with zero dependencies (d1 = []).
    /// - constvars: Inactive constants, seeded with zero dependencies (d1 = []).
    pub fn init_inputs(&mut self, jaxpr: &Jaxpr) {
        if jaxpr.invars.is_empty() {
            return;
        }

        // 1. Initialize input 0 (u) with global DOF singletons: 0 .. N-1
        let u_var_id = &jaxpr.invars[0];
        let u_shape = &jaxpr.var_shapes[u_var_id];
        let total_u_len: usize = if u_shape.is_empty() {
            1
        } else {
            u_shape.iter().product()
        };

        let u_elements: Vec<DependencyNode> = (0..total_u_len)
            .map(|dof| DependencyNode::singleton(dof as u32))
            .collect();

        self.insert(*u_var_id, TensorNode::new(u_elements, u_shape.clone()));
        self.insert_val(*u_var_id, ArrayD::zeros(IxDyn(u_shape)));

        // 2. Initialize secondary inputs (parameters) with empty dependencies
        for param_var_id in &jaxpr.invars[1..] {
            let shape = &jaxpr.var_shapes[param_var_id];
            let len: usize = if shape.is_empty() {
                1
            } else {
                shape.iter().product()
            };
            let elements = vec![DependencyNode::empty(); len];
            self.insert(*param_var_id, TensorNode::new(elements, shape.clone()));
        }

        // 3. Initialize constant variables (constvars) with empty dependencies and concrete values if exported
        for const_var_id in &jaxpr.constvars {
            let shape = &jaxpr.var_shapes[const_var_id];
            let len: usize = if shape.is_empty() {
                1
            } else {
                shape.iter().product()
            };
            let elements = vec![DependencyNode::empty(); len];
            self.insert(*const_var_id, TensorNode::new(elements, shape.clone()));

            if let Some(cv) = jaxpr.const_values.get(const_var_id) {
                if let Ok(arr) = ArrayD::from_shape_vec(IxDyn(&cv.shape), cv.data.clone()) {
                    self.insert_val(*const_var_id, arr);
                }
            }
        }
    }

    fn scan_ref_counts(jaxpr: &Jaxpr, ref_counts: &mut [usize]) {
        for eqn in &jaxpr.eqns {
            // count variable appearances in equation inputs
            for atom in &eqn.invars {
                if let Atom::Var(var_id) = atom {
                    ref_counts[*var_id] += 1;
                }
            }
        }

        // count variables required by the final output
        for &outvar in &jaxpr.outvars {
            ref_counts[outvar] += 1;
        }
    }

    pub fn insert(&mut self, var_id: VarId, tensor: TensorNode) {
        debug_assert!(
            var_id < self.nodes.len(),
            "VarId {} exceeds total variables ({})",
            var_id,
            self.nodes.len()
        );
        self.nodes[var_id] = Some(tensor);
    }

    pub fn insert_val(&mut self, var_id: VarId, val: ArrayD<f64>) {
        debug_assert!(
            var_id < self.values.len(),
            "VarId {} exceeds total variables ({})",
            var_id,
            self.values.len()
        );
        self.values[var_id] = Some(val);
    }

    pub fn get_val(&self, var_id: VarId) -> Option<&ArrayD<f64>> {
        self.values.get(var_id).and_then(|v| v.as_ref())
    }

    pub fn is_nonlinear(&self, var_id: VarId) -> bool {
        self.nonlinear.get(var_id).copied().unwrap_or(false)
    }

    pub fn mark_nonlinear(&mut self, var_id: VarId) {
        if var_id < self.nonlinear.len() {
            self.nonlinear[var_id] = true;
        }
    }

    pub fn is_atom_nonlinear(&self, atom: &Atom) -> bool {
        match atom {
            Atom::Var(var_id) => self.is_nonlinear(*var_id),
            Atom::Literal(_) => false,
        }
    }

    pub fn resolve_atom_val(&self, atom: &Atom) -> Option<ArrayD<f64>> {
        match atom {
            Atom::Var(var_id) => self.get_val(*var_id).cloned(),
            Atom::Literal(val) => Some(ArrayD::from_elem(IxDyn(&[]), *val)),
        }
    }

    /// Retrieves a variable by `var_id`.
    ///
    /// - If this is the **last time** the variable is consumed (`ref_count == 1`),
    ///   it uses `Option::take()` to **MOVE** ownership of the buffer without cloning.
    /// - If the variable will be read again later (`ref_count > 1`), it **CLONES** it.
    pub fn fetch_input(&mut self, var_id: VarId) -> TensorNode {
        debug_assert!(
            self.ref_counts[var_id] > 0,
            "Attempted to read VarId {} after its ref count hit zero",
            var_id
        );

        self.ref_counts[var_id] -= 1;

        if self.ref_counts[var_id] == 0 {
            // LAST USAGE: Take ownership out of the array -> Instant deallocation & zero clone!
            self.nodes[var_id].take().unwrap_or_else(|| {
                panic!("VarId {} was missing when taking final ownership", var_id)
            })
        } else {
            // MULTIPLE USAGES: Clone the tensor node for now
            self.nodes[var_id]
                .as_ref()
                .unwrap_or_else(|| panic!("VarId {} was missing during lookup", var_id))
                .clone()
        }
    }

    /// Resolves an `Atom` (Variable or Literal constant).
    /// Returns an owned `TensorNode`. Literals return a zero-dependency scalar.
    pub fn resolve_atom(&mut self, atom: &Atom) -> TensorNode {
        match atom {
            Atom::Var(var_id) => self.fetch_input(*var_id),
            Atom::Literal(_) => TensorNode::scalar_empty(),
        }
    }

    /// Returns `true` if a variable is still stored in memory.
    pub fn is_live(&self, var_id: VarId) -> bool {
        self.nodes[var_id].is_some()
    }

    /// Returns the current remaining reference count for a variable.
    pub fn ref_count(&self, var_id: VarId) -> usize {
        self.ref_counts[var_id]
    }

    pub(crate) fn resolve_atom_cloned(&self, atom: &Atom) -> TensorNode {
        match atom {
            Atom::Var(var_id) => self.nodes[*var_id]
                .as_ref()
                .unwrap_or_else(|| panic!("VarId {} was missing during lookup", var_id))
                .clone(),
            Atom::Literal(_) => TensorNode::scalar_empty(),
        }
    }
}
