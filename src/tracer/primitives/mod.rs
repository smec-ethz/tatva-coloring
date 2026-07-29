use serde_json::Value;

pub mod contractions;
pub mod elementwise;
pub mod layout;
pub mod subgraph;

/// Helper to parse JSON arrays of integers (e.g., shape, axes, strides).
pub fn parse_usize_array(val: &Value) -> Vec<usize> {
    val.as_array()
        .map(|arr| {
            arr.iter()
                .map(|v| v.as_u64().expect("Expected integer parameter") as usize)
                .collect()
        })
        .unwrap_or_default()
}
