use serde_json::Value;

pub mod contractions;
pub mod elementwise;
pub mod layout;
pub mod subgraph;

/// Helper to parse JSON arrays of non-negative integers (e.g., shape, strides).
pub fn parse_usize_array(val: &Value) -> Vec<usize> {
    if let Some(arr) = val.as_array() {
        arr.iter()
            .filter_map(|v| {
                v.as_u64()
                    .map(|u| u as usize)
                    .or_else(|| v.as_i64().filter(|&i| i >= 0).map(|i| i as usize))
            })
            .collect()
    } else if let Some(u) = val.as_u64() {
        vec![u as usize]
    } else if let Some(i) = val.as_i64() {
        if i >= 0 { vec![i as usize] } else { Vec::new() }
    } else {
        Vec::new()
    }
}

/// Helper to parse axis specs (supporting single integer, arrays, and negative indices).
pub fn parse_axes(val: &Value, ndim: usize) -> Vec<usize> {
    let mut axes = Vec::new();
    let normalize = |i: i64| -> usize {
        if i < 0 {
            (ndim as i64 + i).max(0) as usize
        } else {
            i as usize
        }
    };

    if let Some(arr) = val.as_array() {
        for v in arr {
            if let Some(i) = v.as_i64() {
                axes.push(normalize(i));
            }
        }
    } else if let Some(i) = val.as_i64() {
        axes.push(normalize(i));
    }
    axes
}
