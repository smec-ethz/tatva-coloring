//! Symmetric structural coloring. No Python objects or numerical matrix values live here.
//!
//! Star/acyclic kernels follow Gebremedhin et al., SISC 29(3), 2007, Algorithms
//! 4.1/3.1. Color neutralization follows Montoison et al., arXiv:2505.07308, §3.
use std::time::Instant;

const NONE: usize = usize::MAX;
pub const ORDERS: [&str; 4] = [
    "natural",
    "largest_first",
    "smallest_last",
    "distance2_smallest_last",
];

pub struct Graph {
    n: usize,
    ptr: Vec<usize>,
    adj: Vec<usize>,
    edge_ids: Vec<usize>,
    edges: Vec<(usize, usize)>,
    diagonal: Vec<bool>,
    csr_ptr: Vec<i64>,
    csr_col: Vec<i64>,
    csr_edge: Vec<usize>,
}

impl Graph {
    pub fn new(ptr: &[i64], col: &[i64], n: usize) -> Result<Self, String> {
        if n > i32::MAX as usize {
            return Err("n_dofs exceeds int32 color capacity".into());
        }
        if ptr.len() != n + 1 || ptr.first() != Some(&0) {
            return Err("row_ptr must have length n_dofs + 1 and start at zero".into());
        }
        if ptr.windows(2).any(|p| p[0] < 0 || p[0] > p[1])
            || ptr.last().copied() != Some(col.len() as i64)
        {
            return Err("row_ptr must be nonnegative, monotone, and end at len(col_idx)".into());
        }
        if col.iter().any(|&j| j < 0 || j as usize >= n) {
            return Err("col_idx entries must lie in [0, n_dofs)".into());
        }
        let mut edges = Vec::new();
        let mut diagonal = vec![false; n];
        for i in 0..n {
            for &j in &col[ptr[i] as usize..ptr[i + 1] as usize] {
                let j = j as usize;
                if i == j {
                    diagonal[i] = true;
                } else {
                    edges.push((i.min(j), i.max(j)));
                }
            }
        }
        edges.sort_unstable();
        edges.dedup();
        let mut offsets = vec![0; n + 1];
        for &(a, b) in &edges {
            offsets[a + 1] += 1;
            offsets[b + 1] += 1;
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let mut next = offsets.clone();
        let mut adj = vec![0; edges.len() * 2];
        let mut edge_ids = vec![0; adj.len()];
        for (e, &(a, b)) in edges.iter().enumerate() {
            for (v, w) in [(a, b), (b, a)] {
                adj[next[v]] = w;
                edge_ids[next[v]] = e;
                next[v] += 1;
            }
        }
        // Lexicographic edge insertion already gives sorted adjacency rows.
        let mut csr_ptr = vec![0];
        let mut csr_col = Vec::new();
        let mut csr_edge = Vec::new();
        for v in 0..n {
            let mut diag_pending = diagonal[v];
            for k in offsets[v]..offsets[v + 1] {
                if diag_pending && adj[k] > v {
                    csr_col.push(v as i64);
                    csr_edge.push(NONE);
                    diag_pending = false;
                }
                csr_col.push(adj[k] as i64);
                csr_edge.push(edge_ids[k]);
            }
            if diag_pending {
                csr_col.push(v as i64);
                csr_edge.push(NONE);
            }
            csr_ptr.push(csr_col.len() as i64);
        }
        Ok(Self {
            n,
            ptr: offsets,
            adj,
            edge_ids,
            edges,
            diagonal,
            csr_ptr,
            csr_col,
            csr_edge,
        })
    }

    fn incident(&self, v: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        (self.ptr[v]..self.ptr[v + 1]).map(|k| (self.adj[k], self.edge_ids[k]))
    }

    // Neighborhood in the ORIGINAL graph's square, even when an intermediate
    // vertex has already been removed by smallest-last ordering.
    fn neighborhood(&self, v: usize, square: bool, stamps: &mut [usize], out: &mut Vec<usize>) {
        out.clear();
        stamps[v] = v;
        for (w, _) in self.incident(v) {
            if stamps[w] != v {
                stamps[w] = v;
                out.push(w);
            }
            if square {
                for (x, _) in self.incident(w) {
                    if stamps[x] != v {
                        stamps[x] = v;
                        out.push(x);
                    }
                }
            }
        }
    }
}

// Indexed decrease-key heap: unlike a lazy heap it never accumulates stale
// entries proportional to the (possibly dense) squared graph.
struct DegreeHeap {
    heap: Vec<usize>,
    pos: Vec<usize>,
    degree: Vec<usize>,
}
impl DegreeHeap {
    fn new(degree: Vec<usize>) -> Self {
        let n = degree.len();
        let mut h = Self {
            heap: (0..n).collect(),
            pos: (0..n).collect(),
            degree,
        };
        for i in (0..n / 2).rev() {
            h.down(i);
        }
        h
    }
    fn less(&self, i: usize, j: usize) -> bool {
        let (a, b) = (self.heap[i], self.heap[j]);
        (self.degree[a], a) < (self.degree[b], b)
    }
    fn swap(&mut self, i: usize, j: usize) {
        self.heap.swap(i, j);
        self.pos[self.heap[i]] = i;
        self.pos[self.heap[j]] = j;
    }
    fn down(&mut self, mut i: usize) {
        loop {
            let mut j = 2 * i + 1;
            if j >= self.heap.len() {
                break;
            }
            if j + 1 < self.heap.len() && self.less(j + 1, j) {
                j += 1;
            }
            if !self.less(j, i) {
                break;
            }
            self.swap(i, j);
            i = j;
        }
    }
    fn pop(&mut self) -> Option<usize> {
        let v = *self.heap.first()?;
        self.swap(0, self.heap.len() - 1);
        self.heap.pop();
        self.pos[v] = NONE;
        if !self.heap.is_empty() {
            self.down(0);
        }
        Some(v)
    }
    fn decrease(&mut self, v: usize) {
        let mut i = self.pos[v];
        if i == NONE {
            return;
        }
        self.degree[v] -= 1;
        while i > 0 {
            let parent = (i - 1) / 2;
            if !self.less(i, parent) {
                break;
            }
            self.swap(i, parent);
            i = parent;
        }
    }
}

fn order(g: &Graph, name: &str) -> Vec<usize> {
    let mut vertices: Vec<_> = (0..g.n).collect();
    match name {
        "natural" => vertices,
        "largest_first" => {
            vertices.sort_unstable_by_key(|&v| (std::cmp::Reverse(g.ptr[v + 1] - g.ptr[v]), v));
            vertices
        }
        _ => {
            let square = name == "distance2_smallest_last";
            let mut stamps = vec![NONE; g.n];
            let mut neighbors = Vec::new();
            let mut degree = Vec::with_capacity(g.n);
            for v in 0..g.n {
                g.neighborhood(v, square, &mut stamps, &mut neighbors);
                degree.push(neighbors.len());
            }
            stamps.fill(NONE);
            let mut heap = DegreeHeap::new(degree);
            vertices.clear();
            while let Some(v) = heap.pop() {
                g.neighborhood(v, square, &mut stamps, &mut neighbors);
                for &w in &neighbors {
                    heap.decrease(w);
                }
                vertices.push(v);
            }
            vertices.reverse();
            vertices
        }
    }
}

fn distance2(g: &Graph) -> Vec<usize> {
    let mut colors = vec![NONE; g.n];
    let mut forbidden = vec![NONE; g.n];
    for v in 0..g.n {
        for (w, _) in g.incident(v) {
            if colors[w] != NONE {
                forbidden[colors[w]] = v;
            }
            for (x, _) in g.incident(w) {
                if colors[x] != NONE {
                    forbidden[colors[x]] = v;
                }
            }
        }
        colors[v] = (0..g.n).find(|&c| forbidden[c] != v).unwrap();
    }
    colors
}

fn star(g: &Graph, vertices: &[usize]) -> Vec<usize> {
    let mut colors = vec![NONE; g.n];
    let mut forbidden = vec![NONE; g.n];
    let mut first = vec![(NONE, NONE, NONE); g.n];
    let mut treated = vec![NONE; g.n];
    let mut stars = vec![NONE; g.edges.len()];
    let mut hubs = Vec::new();
    for &v in vertices {
        for (w, edge) in g.incident(v).filter(|&(w, _)| colors[w] != NONE) {
            let c = colors[w];
            forbidden[c] = v;
            let (stamp, q, _) = first[c];
            if stamp == v {
                for y in [q, w] {
                    if treated[y] != v {
                        for (x, _) in g.incident(y) {
                            if colors[x] != NONE {
                                forbidden[colors[x]] = v;
                            }
                        }
                        treated[y] = v;
                    }
                }
            } else {
                first[c] = (v, w, edge);
                for (x, wx) in g.incident(w) {
                    if colors[x] != NONE && hubs[stars[wx]] == x {
                        forbidden[colors[x]] = v;
                    }
                }
            }
        }
        colors[v] = (0..g.n).find(|&c| forbidden[c] != v).unwrap();
        for (w, edge) in g.incident(v).filter(|&(w, _)| colors[w] != NONE) {
            if let Some((_, wx)) = g
                .incident(w)
                .find(|&(x, _)| x != v && colors[x] == colors[v])
            {
                let s = stars[wx];
                hubs[s] = w;
                stars[edge] = s;
            } else {
                let (_, q, vq) = first[colors[w]];
                if q != w {
                    let s = stars[vq];
                    hubs[s] = v;
                    stars[edge] = s;
                } else {
                    stars[edge] = hubs.len();
                    hubs.push(NONE);
                }
            }
        }
    }
    colors
}

struct Forest {
    parent: Vec<usize>,
    rank: Vec<u8>,
}
impl Forest {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }
    fn root(&mut self, mut e: usize) -> usize {
        while self.parent[e] != e {
            self.parent[e] = self.parent[self.parent[e]];
            e = self.parent[e];
        }
        e
    }
    fn union(&mut self, a: usize, b: usize) {
        let (mut a, mut b) = (self.root(a), self.root(b));
        if a == b {
            return;
        }
        if self.rank[a] < self.rank[b] {
            std::mem::swap(&mut a, &mut b);
        }
        self.parent[b] = a;
        if self.rank[a] == self.rank[b] {
            self.rank[a] += 1;
        }
    }
}

fn acyclic(g: &Graph, vertices: &[usize]) -> Vec<usize> {
    let mut colors = vec![NONE; g.n];
    let mut forbidden = vec![NONE; g.n];
    let mut first = vec![(NONE, NONE); g.n];
    let mut visited = vec![(NONE, NONE); g.edges.len()];
    let mut forest = Forest::new(g.edges.len());
    for &v in vertices {
        for (w, _) in g.incident(v) {
            if colors[w] != NONE {
                forbidden[colors[w]] = v;
            }
        }
        for (w, _) in g.incident(v).filter(|&(w, _)| colors[w] != NONE) {
            for (x, edge) in g.incident(w) {
                let c = colors[x];
                if c != NONE && forbidden[c] != v {
                    let root = forest.root(edge);
                    let (stamp, previous) = visited[root];
                    if stamp != v {
                        visited[root] = (v, w);
                    } else if previous != w {
                        forbidden[c] = v;
                    }
                }
            }
        }
        colors[v] = (0..g.n).find(|&c| forbidden[c] != v).unwrap();
        for (w, edge) in g.incident(v).filter(|&(w, _)| colors[w] != NONE) {
            let c = colors[w];
            if first[c].0 == v {
                forest.union(edge, first[c].1);
            } else {
                first[c] = (v, edge);
            }
        }
        for (w, edge) in g.incident(v).filter(|&(w, _)| colors[w] != NONE) {
            for (x, wx) in g.incident(w) {
                if x != v && colors[x] == colors[v] {
                    forest.union(edge, wx);
                }
            }
        }
    }
    colors
}

struct Component {
    edges: Vec<usize>,
    hub: Option<usize>,
}

// Reconstruct component identities from the ORIGINAL colors, before neutral
// classes are collapsed. Used for all kernels, including the baseline candidate.
fn components(g: &Graph, colors: &[usize]) -> Vec<Component> {
    let mut forest = Forest::new(g.edges.len());
    let mut first = vec![(NONE, NONE); g.n];
    for v in 0..g.n {
        for (w, edge) in g.incident(v) {
            let c = colors[w];
            if first[c].0 == v {
                forest.union(edge, first[c].1);
            } else {
                first[c] = (v, edge);
            }
        }
    }
    let mut index = vec![NONE; g.edges.len()];
    let mut out: Vec<Component> = Vec::new();
    for e in 0..g.edges.len() {
        let root = forest.root(e);
        if index[root] == NONE {
            index[root] = out.len();
            out.push(Component {
                edges: Vec::new(),
                hub: None,
            });
        }
        out[index[root]].edges.push(e);
    }
    for comp in &mut out {
        let (a, b) = g.edges[comp.edges[0]];
        comp.hub = [a, b].into_iter().find(|&v| {
            comp.edges.iter().all(|&e| {
                let (x, y) = g.edges[e];
                x == v || y == v
            })
        });
    }
    out
}

fn neutralize(g: &Graph, original: &[usize], comps: &mut [Component], enabled: bool) -> Vec<i32> {
    let count = original.iter().max().map_or(0, |c| c + 1);
    let mut needed = vec![!enabled; count];
    for (v, &diag) in g.diagonal.iter().enumerate() {
        if diag {
            needed[original[v]] = true;
        }
    }
    for comp in comps.iter().filter(|c| c.edges.len() > 1) {
        if let Some(hub) = comp.hub {
            needed[original[hub]] = true;
        } else {
            let (a, b) = g.edges[comp.edges[0]];
            needed[original[a]] = true;
            needed[original[b]] = true;
        }
    }
    for comp in comps.iter_mut().filter(|c| c.edges.len() == 1) {
        let (a, b) = g.edges[comp.edges[0]];
        // Canonical edge order and smallest endpoint resolve arbitrary choices.
        let hub = if needed[original[a]] || !needed[original[b]] {
            a
        } else {
            b
        };
        needed[original[hub]] = true;
        comp.hub = Some(hub);
    }
    let mut remap = vec![-1; count];
    let mut next = 0;
    for c in 0..count {
        if needed[c] {
            remap[c] = next;
            next += 1;
        }
    }
    original.iter().map(|&c| remap[c]).collect()
}

pub struct CandidateStats {
    pub algorithm: String,
    pub ordering: String,
    pub recovery_method: String,
    pub before: usize,
    pub after: usize,
    pub ordering_seconds: f64,
    pub coloring_seconds: f64,
}
struct Candidate {
    colors: Vec<i32>,
    comps: Vec<Component>,
    algorithm: String,
    ordering: String,
    substitution: bool,
    key: (usize, bool, usize, bool),
}

pub struct Plan {
    pub colors: Vec<i32>,
    pub row_ptr: Vec<i64>,
    pub col_idx: Vec<i64>,
    pub group_ptr: Vec<i64>,
    pub group_dofs: Vec<i64>,
    pub algorithm: String,
    pub ordering: String,
    pub recovery_method: String,
    pub direct_positions: Vec<i64>,
    pub source_rows: Vec<i64>,
    pub source_colors: Vec<i64>,
    pub edge_positions: Vec<i64>,
    pub edge_mirrors: Vec<i64>,
    pub read_rows: Vec<i64>,
    pub read_colors: Vec<i64>,
    pub update_rows: Vec<i64>,
    pub update_colors: Vec<i64>,
    pub level_ptr: Vec<i64>,
    pub stats: Vec<CandidateStats>,
    pub preparation_seconds: f64,
}

pub fn prepare(
    ptr: &[i64],
    col: &[i64],
    n: usize,
    method: &str,
    orders: &[String],
    post: bool,
) -> Result<Plan, String> {
    let start = Instant::now();
    if !["auto", "star", "acyclic"].contains(&method) {
        return Err("method must be 'auto', 'star', or 'acyclic'".into());
    }
    if orders.is_empty() || orders.iter().any(|o| !ORDERS.contains(&o.as_str())) {
        return Err(format!(
            "orderings must be a nonempty sequence drawn from {ORDERS:?}"
        ));
    }
    let g = Graph::new(ptr, col, n)?;
    let mut best: Option<Candidate> = None;
    let mut stats = Vec::new();
    let mut consider = |original: Vec<usize>,
                        algorithm: &str,
                        ordering: &str,
                        substitution: bool,
                        order_seconds: f64,
                        color_seconds: f64,
                        order_index: usize| {
        let before = original.iter().max().map_or(0, |c| c + 1);
        let mut comps = components(&g, &original);
        let colors = neutralize(&g, &original, &mut comps, post);
        let after = colors.iter().copied().max().map_or(0, |c| (c + 1) as usize);
        stats.push(CandidateStats {
            algorithm: algorithm.into(),
            ordering: ordering.into(),
            recovery_method: if substitution {
                "substitution"
            } else {
                "direct"
            }
            .into(),
            before,
            after,
            ordering_seconds: order_seconds,
            coloring_seconds: color_seconds,
        });
        let key = (after, substitution, order_index, algorithm == "distance2");
        if best.as_ref().is_none_or(|b| key < b.key) {
            best = Some(Candidate {
                colors,
                comps,
                algorithm: algorithm.into(),
                ordering: ordering.into(),
                substitution,
                key,
            });
        }
    };
    let t = Instant::now();
    let baseline = distance2(&g);
    consider(
        baseline,
        "distance2",
        "natural",
        method == "acyclic",
        0.0,
        t.elapsed().as_secs_f64(),
        orders
            .iter()
            .position(|o| o == "natural")
            .unwrap_or(orders.len()),
    );
    for (i, name) in orders.iter().enumerate() {
        let t = Instant::now();
        let vertices = order(&g, name);
        let order_seconds = t.elapsed().as_secs_f64();
        if method != "acyclic" {
            let t = Instant::now();
            let c = star(&g, &vertices);
            consider(
                c,
                "star",
                name,
                false,
                order_seconds,
                t.elapsed().as_secs_f64(),
                i,
            );
        }
        if method != "star" {
            let t = Instant::now();
            let c = acyclic(&g, &vertices);
            consider(
                c,
                "acyclic",
                name,
                true,
                order_seconds,
                t.elapsed().as_secs_f64(),
                i,
            );
        }
    }
    let mut plan = compile(&g, best.unwrap())?;
    plan.stats = stats;
    plan.preparation_seconds = start.elapsed().as_secs_f64();
    Ok(plan)
}

fn compile(g: &Graph, candidate: Candidate) -> Result<Plan, String> {
    let Candidate {
        colors,
        comps,
        algorithm,
        ordering,
        substitution,
        key,
        ..
    } = candidate;
    let mut group_ptr = vec![0i64; key.0 + 1];
    for &c in &colors {
        if c >= 0 {
            group_ptr[c as usize + 1] += 1;
        }
    }
    for c in 0..key.0 {
        group_ptr[c + 1] += group_ptr[c];
    }
    let mut cursor = group_ptr.clone();
    let mut group_dofs = vec![0; *group_ptr.last().unwrap() as usize];
    for (v, &c) in colors.iter().enumerate() {
        if c >= 0 {
            group_dofs[cursor[c as usize] as usize] = v as i64;
            cursor[c as usize] += 1;
        }
    }
    let mut plan = Plan {
        colors,
        row_ptr: g.csr_ptr.clone(),
        col_idx: g.csr_col.clone(),
        group_ptr,
        group_dofs,
        algorithm,
        ordering,
        recovery_method: if substitution {
            "substitution"
        } else {
            "direct"
        }
        .into(),
        direct_positions: Vec::new(),
        source_rows: Vec::new(),
        source_colors: Vec::new(),
        edge_positions: Vec::new(),
        edge_mirrors: Vec::new(),
        read_rows: Vec::new(),
        read_colors: Vec::new(),
        update_rows: Vec::new(),
        update_colors: Vec::new(),
        level_ptr: vec![0],
        stats: Vec::new(),
        preparation_seconds: 0.0,
    };
    let mut positions = vec![(NONE, NONE); g.edges.len()];
    for v in 0..g.n {
        for k in g.csr_ptr[v] as usize..g.csr_ptr[v + 1] as usize {
            let e = g.csr_edge[k];
            if e == NONE {
                plan.direct_positions.push(k as i64);
                plan.source_rows.push(v as i64);
                plan.source_colors.push(plan.colors[v] as i64);
            } else if g.edges[e].0 == v {
                positions[e].0 = k;
            } else {
                positions[e].1 = k;
            }
        }
    }
    // Instructions are bucketed by dependency depth. Within a level multiple
    // edges may update the same residual; consumers must use scatter-add.
    let mut levels: Vec<Vec<(usize, usize, usize)>> = Vec::new();
    let mut parent = vec![NONE; g.n];
    let mut parent_edge = vec![NONE; g.n];
    let mut visited = vec![NONE; g.n];
    let mut height = vec![0; g.n];
    let mut component_of_edge = vec![NONE; g.edges.len()];
    for (id, comp) in comps.iter().enumerate() {
        for &e in &comp.edges {
            component_of_edge[e] = id;
        }
    }
    for (id, comp) in comps.iter().enumerate() {
        if let Some(hub) = comp.hub {
            if plan.colors[hub] < 0 {
                return Err("internal error: neutral star hub".into());
            }
            for &e in &comp.edges {
                let (a, b) = g.edges[e];
                let leaf = if a == hub { b } else { a };
                for k in [positions[e].0, positions[e].1] {
                    plan.direct_positions.push(k as i64);
                    plan.source_rows.push(leaf as i64);
                    plan.source_colors.push(plan.colors[hub] as i64);
                }
            }
        } else {
            if !substitution {
                return Err("internal error: non-star component in direct recovery".into());
            }
            let root = g.edges[comp.edges[0]].0;
            let mut bfs = vec![root];
            parent[root] = root;
            visited[root] = id;
            height[root] = 0;
            let mut i = 0;
            while i < bfs.len() {
                let v = bfs[i];
                i += 1;
                for (w, e) in g.incident(v) {
                    if component_of_edge[e] == id && w != parent[v] {
                        if visited[w] == id {
                            return Err("internal error: cycle in two-colored tree".into());
                        }
                        visited[w] = id;
                        parent[w] = v;
                        parent_edge[w] = e;
                        height[w] = 0;
                        bfs.push(w);
                    }
                }
            }
            if bfs.len() != comp.edges.len() + 1 {
                return Err("internal error: invalid two-colored tree".into());
            }
            for &v in bfs.iter().skip(1).rev() {
                let h = height[v];
                let p = parent[v];
                if levels.len() <= h {
                    levels.resize_with(h + 1, Vec::new);
                }
                levels[h].push((v, p, parent_edge[v]));
                height[p] = height[p].max(h + 1);
            }
        }
    }
    for level in levels {
        for (leaf, p, e) in level {
            plan.edge_positions.push(positions[e].0 as i64);
            plan.edge_mirrors.push(positions[e].1 as i64);
            plan.read_rows.push(leaf as i64);
            plan.read_colors.push(plan.colors[p] as i64);
            plan.update_rows.push(p as i64);
            plan.update_colors.push(plan.colors[leaf] as i64);
        }
        plan.level_ptr.push(plan.edge_positions.len() as i64);
    }
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(g: &Graph, colors: &[usize], is_star: bool) {
        for &(a, b) in &g.edges {
            assert_ne!(colors[a], colors[b]);
        }
        if is_star {
            for a in 0..g.n {
                for (b, _) in g.incident(a) {
                    for (c, _) in g.incident(b) {
                        for (d, _) in g.incident(c) {
                            if a != c && a != d && b != d {
                                assert!(colors[a] != colors[c] || colors[b] != colors[d]);
                            }
                        }
                    }
                }
            }
        } else {
            let k = colors.iter().max().map_or(0, |c| c + 1);
            for x in 0..k {
                for y in x + 1..k {
                    let mut f = Forest::new(g.n);
                    for &(a, b) in &g.edges {
                        if (colors[a] == x && colors[b] == y) || (colors[a] == y && colors[b] == x)
                        {
                            assert_ne!(f.root(a), f.root(b));
                            f.union(a, b);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn exhaustive_graphs_and_orders() {
        for n in 0..=5 {
            let pairs: Vec<_> = (0..n)
                .flat_map(|a| (a + 1..n).map(move |b| (a, b)))
                .collect();
            for mask in 0..1usize << pairs.len() {
                let mut ptr = vec![0];
                let mut col = Vec::new();
                for v in 0..n {
                    for (e, &(a, b)) in pairs.iter().enumerate() {
                        if a == v && mask & (1 << e) != 0 {
                            col.push(b as i64);
                        }
                    }
                    ptr.push(col.len() as i64);
                }
                let g = Graph::new(&ptr, &col, n).unwrap();
                check(&g, &distance2(&g), true);
                for name in ORDERS {
                    let vertices = order(&g, name);
                    check(&g, &star(&g, &vertices), true);
                    check(&g, &acyclic(&g, &vertices), false);
                }
            }
        }
    }

    #[test]
    fn randomized_graphs_and_vertex_permutations() {
        let mut state = 734u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            state >> 32
        };
        for n in [8, 19, 37] {
            for threshold in [5, 25, 75] {
                let mut ptr = vec![0];
                let mut col = Vec::new();
                for a in 0..n {
                    for b in a + 1..n {
                        if next() % 100 < threshold {
                            col.push(b as i64);
                        }
                    }
                    ptr.push(col.len() as i64);
                }
                let g = Graph::new(&ptr, &col, n).unwrap();
                for name in ORDERS {
                    let vertices = order(&g, name);
                    check(&g, &star(&g, &vertices), true);
                    check(&g, &acyclic(&g, &vertices), false);
                }
                let mut vertices: Vec<_> = (0..n).collect();
                for _ in 0..4 {
                    for i in (1..n).rev() {
                        vertices.swap(i, next() as usize % (i + 1));
                    }
                    check(&g, &star(&g, &vertices), true);
                    check(&g, &acyclic(&g, &vertices), false);
                }
            }
        }
    }

    #[test]
    fn square_order_matches_explicit_square() {
        let g = Graph::new(&[0, 2, 3, 4, 5, 5], &[1, 4, 2, 3, 4], 5).unwrap();
        let mut ptr = vec![0];
        let mut col = Vec::new();
        let mut stamps = vec![NONE; g.n];
        let mut neighbors = Vec::new();
        for v in 0..g.n {
            g.neighborhood(v, true, &mut stamps, &mut neighbors);
            col.extend(neighbors.iter().map(|&w| w as i64));
            ptr.push(col.len() as i64);
        }
        let square = Graph::new(&ptr, &col, g.n).unwrap();
        assert_eq!(
            order(&g, "distance2_smallest_last"),
            order(&square, "smallest_last")
        );
    }
}
