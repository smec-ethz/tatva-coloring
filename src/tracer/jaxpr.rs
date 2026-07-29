use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub type VarId = usize;
pub type VarShapes = HashMap<VarId, Vec<usize>>;

/// An input to an equation can be either a Variable ID or a Literal constant value.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", content = "value")]
pub enum Atom {
    Var(VarId),
    Literal(f64),
}

/// A single operation in the JAXPR graph
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JaxprEqn {
    pub primitive: String,
    pub invars: Vec<Atom>,
    pub outvars: Vec<VarId>,
    /// Primitive params (axes, dim_numbers, slice bounds, ...)
    pub params: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstValue {
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
}

/// The entire graph
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Jaxpr {
    pub constvars: Vec<VarId>,
    pub invars: Vec<VarId>,
    pub outvars: Vec<VarId>,
    pub eqns: Vec<JaxprEqn>,
    /// Array shapes for each variable ID
    pub var_shapes: VarShapes,
    /// Constant variable values mapped by VarId
    #[serde(default)]
    pub const_values: HashMap<VarId, ConstValue>,
    /// Total number of unique variables in the graph
    pub num_total_vars: usize,
}
