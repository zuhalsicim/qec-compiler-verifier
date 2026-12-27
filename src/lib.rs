//! Planar surface-code syndrome simulator, Union-Find peeling decoder, and
//! exact bitmask-DP MWPM decoder with FP64 / FP32 / INT8 quantized LLR weights.
//! Zero external dependencies; deterministic Xorshift64* PRNG.

use std::collections::VecDeque;

#[derive(Clone)]
pub struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Unrotated planar surface code of distance `d` (odd, >= 3):
/// - Stabilizer vertices: `d` rows x `(d - 1)` cols -> `n_checks = d * (d - 1)`.
/// - Horizontal data qubits: `d * d` edges. For row `r`:
///     * `c = 0`: Left boundary `B_L` <-> `(r, 0)`
///     * `1 <= c <= d - 2`: `(r, c - 1)` <-> `(r, c)`
///     * `c = d - 1`: `(r, d - 2)` <-> Right boundary `B_R`
/// - Vertical data qubits: `(d - 1) * (d - 1)` edges connecting `(r, c)` <-> `(r + 1, c)`.
/// - Logical X parity is odd iff the residual error crosses `B_L` an odd number of times.
pub struct PlanarSurfaceCode {
    pub d: usize,
    pub n_checks: usize,
    pub n_data: usize,
    /// Endpoints (u, v) for each data edge; boundary encoded as:
    /// `n_checks` = Left boundary B_L, `n_checks + 1` = Right boundary B_R.
    pub edges: Vec<(usize, usize)>,
    /// Adjacency list per stabilizer check: Vec<(neighbor_node, edge_idx)>.
    pub adj: Vec<Vec<(usize, usize)>>,
    /// Per-qubit heterogeneous physical error multipliers (models QPU calibration drift).
    pub noise_mult: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightPrecision {
    Fp64,
    Fp32,
    Int8,
}

impl PlanarSurfaceCode {
    pub fn new(d: usize) -> Self {
        assert!(d >= 3 && d % 2 == 1, "code distance d must be odd and >= 3");
        let cols = d - 1;
        let n_checks = d * cols;
        let b_left = n_checks;
        let b_right = n_checks + 1;

        let mut edges = Vec::with_capacity(d * d + (d - 1) * (d - 1));
        let mut adj = vec![Vec::new(); n_checks];

        // Horizontal edges: index r * d + c
        for r in 0..d {
            for c in 0..d {
                let (u, v) = if c == 0 {
                    (b_left, r * cols)
                } else if c == d - 1 {
                    (r * cols + (cols - 1), b_right)
                } else {
                    (r * cols + (c - 1), r * cols + c)
                };
                let e_idx = edges.len();
                edges.push((u, v));
                if u < n_checks {
                    adj[u].push((v, e_idx));
                }
                if v < n_checks {
                    adj[v].push((u, e_idx));
                }
            }
        }

        // Vertical edges
        for r in 0..(d - 1) {
            for c in 0..cols {
                let u = r * cols + c;
                let v = (r + 1) * cols + c;
                let e_idx = edges.len();
                edges.push((u, v));
                adj[u].push((v, e_idx));
                adj[v].push((u, e_idx));
            }
        }

        let n_data = edges.len();
        // Deterministic spatial calibration profile in [0.65, 1.55]
        let mut rng = XorShift64::new(0x51A7_0000 ^ (d as u64));
        let mut noise_mult = Vec::with_capacity(n_data);
        for _ in 0..n_data {
            noise_mult.push(0.65 + 0.90 * rng.next_f64());
        }

        Self {
            d,
            n_checks,
            n_data,
            edges,
            adj,
            noise_mult,
        }
    }

    #[inline]
    pub fn b_left(&self) -> usize {
        self.n_checks
    }

    #[inline]
    pub fn b_right(&self) -> usize {
        self.n_checks + 1
    }

    #[inline]
    pub fn is_left_boundary_edge(&self, e_idx: usize) -> bool {
        self.edges[e_idx].0 == self.b_left()
    }

    /// Extract syndrome vector and true left-boundary parity from a data-qubit error vector.
    pub fn extract_syndrome(&self, errors: &[bool]) -> (Vec<bool>, bool) {
        let mut syn = vec![false; self.n_checks];
        let mut left_parity = false;
        for (e_idx, &err) in errors.iter().enumerate() {
            if !err {
                continue;
            }
            let (u, v) = self.edges[e_idx];
            if u < self.n_checks {
                syn[u] = !syn[u];
            } else if u == self.b_left() {
                left_parity = !left_parity;
            }
            if v < self.n_checks {
                syn[v] = !syn[v];
            }
        }
        (syn, left_parity)
    }

    /// Compute per-edge LLR weights under FP64, FP32, or INT8 FPGA quantization.
    pub fn edge_weights(&self, base_p: f64, prec: WeightPrecision) -> Vec<f64> {
        let raw: Vec<f64> = self
            .noise_mult
            .iter()
            .map(|&m| {
                let p = (base_p * m).clamp(1e-7, 0.45);
                ((1.0 - p) / p).ln()
            })
            .collect();

        match prec {
            WeightPrecision::Fp64 => raw,
            WeightPrecision::Fp32 => raw.into_iter().map(|w| (w as f32) as f64).collect(),
            WeightPrecision::Int8 => {
                let max_w = raw.iter().copied().fold(1e-9_f64, f64::max);
                let scale = 127.0 / max_w;
                raw.into_iter()
                    .map(|w| ((w * scale).round().clamp(1.0, 127.0)) / scale)
                    .collect()
            }
        }
    }

    /// Precompute all-pairs shortest path weights between all checks and left/right boundaries
    /// using Dijkstra (fast because n_checks <= 72 for d <= 9).
    pub fn precompute_shortest_paths(&self, weights: &[f64]) -> MatchingGraph {
        let n = self.n_checks;
        let mut dist = vec![vec![f64::INFINITY; n]; n];
        let mut to_left = vec![f64::INFINITY; n];
        let mut to_right = vec![f64::INFINITY; n];

        for src in 0..n {
            let mut d_arr = vec![f64::INFINITY; n + 2];
            let mut visited = vec![false; n + 2];
            d_arr[src] = 0.0;

            for _ in 0..(n + 2) {
                let mut best_u = usize::MAX;
                let mut best_d = f64::INFINITY;
                for u in 0..(n + 2) {
                    if !visited[u] && d_arr[u] < best_d {
                        best_d = d_arr[u];
                        best_u = u;
                    }
                }
                if best_u == usize::MAX {
                    break;
                }
                visited[best_u] = true;
                if best_u < n {
                    for &(v, e_idx) in &self.adj[best_u] {
                        let nd = best_d + weights[e_idx];
                        if nd < d_arr[v] {
                            d_arr[v] = nd;
                        }
                    }
                }
            }

            dist[src][..n].copy_from_slice(&d_arr[..n]);
            to_left[src] = d_arr[self.b_left()];
            to_right[src] = d_arr[self.b_right()];
        }

        MatchingGraph {
            dist,
            to_left,
            to_right,
        }
    }

    /// Exact bitmask-DP MWPM decoder for <= 14 defects (greedy fallback for > 14).
    /// Returns predicted left-boundary correction parity (true iff correction crosses B_L odd times).
    pub fn decode_mwpm_parity(&self, syndrome: &[bool], mg: &MatchingGraph) -> bool {
        let mut defects = Vec::with_capacity(16);
        for (idx, &s) in syndrome.iter().enumerate() {
            if s {
                defects.push(idx);
            }
        }
        let k = defects.len();
        if k == 0 {
            return false;
        }
        if k > 14 {
            return self.decode_greedy_parity(&defects, mg);
        }

        let states = 1usize << k;
        let mut dp = vec![f64::INFINITY; states];
        let mut par = vec![false; states];
        dp[0] = 0.0;

        for mask in 1..states {
            let i = mask.trailing_zeros() as usize;
            let u = defects[i];
            let without_i = mask ^ (1 << i);

            // Option 1: match defect i to nearest boundary (B_L or B_R)
            let (b_cost, crosses_left) = if mg.to_left[u] <= mg.to_right[u] {
                (mg.to_left[u], true)
            } else {
                (mg.to_right[u], false)
            };
            let mut best_cost = b_cost + dp[without_i];
            let mut best_par = par[without_i] ^ crosses_left;

            // Option 2: pair defect i with another defect j > i (interior path crosses B_L 0 times)
            let mut rem = without_i;
            while rem != 0 {
                let j = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let v = defects[j];
                let cand = mg.dist[u][v] + dp[without_i ^ (1 << j)];
                if cand < best_cost {
                    best_cost = cand;
                    best_par = par[without_i ^ (1 << j)];
                }
            }
            dp[mask] = best_cost;
            par[mask] = best_par;
        }
        par[states - 1]
    }

    fn decode_greedy_parity(&self, defects: &[usize], mg: &MatchingGraph) -> bool {
        let mut active = vec![true; defects.len()];
        let mut rem = defects.len();
        let mut left_par = false;

        while rem > 0 {
            let mut best_cost = f64::INFINITY;
            let mut best_pair: Option<(usize, Option<usize>, bool)> = None;

            for i in 0..defects.len() {
                if !active[i] {
                    continue;
                }
                let u = defects[i];
                let (bc, is_l) = if mg.to_left[u] <= mg.to_right[u] {
                    (mg.to_left[u], true)
                } else {
                    (mg.to_right[u], false)
                };
                if bc < best_cost {
                    best_cost = bc;
                    best_pair = Some((i, None, is_l));
                }
                for j in (i + 1)..defects.len() {
                    if !active[j] {
                        continue;
                    }
                    let c = mg.dist[u][defects[j]];
                    if c < best_cost {
                        best_cost = c;
                        best_pair = Some((i, Some(j), false));
                    }
                }
            }

            if let Some((i, opt_j, is_l)) = best_pair {
                active[i] = false;
                rem -= 1;
                if let Some(j) = opt_j {
                    active[j] = false;
                    rem -= 1;
                } else if is_l {
                    left_par = !left_par;
                }
            } else {
                break;
            }
        }
        left_par
    }

    /// Union-Find cluster growth + spanning-forest peeling decoder (`O(d^2 alpha(d^2))`).
    /// Returns predicted left-boundary parity.
    pub fn decode_union_find_parity(&self, syndrome: &[bool]) -> bool {
        let n = self.n_checks;
        let mut any_defect = false;
        for &s in syndrome {
            if s {
                any_defect = true;
                break;
            }
        }
        if !any_defect {
            return false;
        }

        // DSU over stabilizer checks [0..n)
        let mut parent: Vec<usize> = (0..n).collect();
        let mut odd: Vec<bool> = syndrome.to_vec();
        let mut touches_boundary: Vec<Option<usize>> = vec![None; n]; // Stores boundary edge index if touching
        let mut active_edge = vec![false; self.n_data];
        let mut edge_growth = vec![0u8; self.n_data];
        let mut in_odd_frontier = vec![false; n];

        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }

        // Grow odd non-boundary clusters in half-steps until every cluster is even or touches boundary.
        loop {
            let mut has_odd = false;
            for (v, slot) in in_odd_frontier.iter_mut().enumerate().take(n) {
                let r = find(&mut parent, v);
                let active = odd[r] && touches_boundary[r].is_none();
                *slot = active;
                if active {
                    has_odd = true;
                }
            }
            if !has_odd {
                break;
            }

            let mut newly_fused_interior = Vec::new();
            let mut newly_fused_boundary = Vec::new();

            for (e_idx, &(u, v)) in self.edges.iter().enumerate() {
                if active_edge[e_idx] {
                    continue;
                }
                let mut inc = 0u8;
                if u < n && in_odd_frontier[u] {
                    inc += 1;
                }
                if v < n && in_odd_frontier[v] {
                    inc += 1;
                }
                if inc > 0 {
                    edge_growth[e_idx] = edge_growth[e_idx].saturating_add(inc);
                    if edge_growth[e_idx] >= 2 {
                        if u < n && v < n {
                            newly_fused_interior.push(e_idx);
                        } else {
                            newly_fused_boundary.push(e_idx);
                        }
                    }
                }
            }

            // Fuse interior edges before boundary edges to prefer weight-2 interior pairs over boundary splits.
            for e_idx in newly_fused_interior {
                let (u, v) = self.edges[e_idx];
                let ru = find(&mut parent, u);
                let rv = find(&mut parent, v);
                if ru != rv {
                    active_edge[e_idx] = true;
                    parent[rv] = ru;
                    odd[ru] ^= odd[rv];
                    if touches_boundary[ru].is_none() {
                        touches_boundary[ru] = touches_boundary[rv];
                    }
                }
            }
            for e_idx in newly_fused_boundary {
                let (u, v) = self.edges[e_idx];
                let chk = if u < n { u } else { v };
                let r = find(&mut parent, chk);
                if odd[r] && touches_boundary[r].is_none() {
                    active_edge[e_idx] = true;
                    touches_boundary[r] = Some(e_idx);
                }
            }
        }

        // Build spanning forest over active edges and peel bottom-up.
        let mut tree_adj = vec![Vec::<(usize, usize)>::new(); n];
        for (e_idx, &act) in active_edge.iter().enumerate() {
            if !act {
                continue;
            }
            let (u, v) = self.edges[e_idx];
            if u < n && v < n {
                tree_adj[u].push((v, e_idx));
                tree_adj[v].push((u, e_idx));
            }
        }

        let mut visited = vec![false; n];
        let mut defect_work = syndrome.to_vec();
        let mut left_parity = false;

        for start in 0..n {
            if visited[start] {
                continue;
            }
            let root_id = find(&mut parent, start);
            // If this cluster touches a boundary via `b_edge`, root BFS at that boundary-adjacent check.
            let b_edge_opt = touches_boundary[root_id];
            let bfs_root = if let Some(be) = b_edge_opt {
                let (u, v) = self.edges[be];
                if u < n {
                    u
                } else {
                    v
                }
            } else {
                start
            };
            if visited[bfs_root] {
                continue;
            }

            let mut order = Vec::new();
            let mut bfs_parent = vec![None::<(usize, usize)>; n];
            let mut q = VecDeque::new();
            visited[bfs_root] = true;
            q.push_back(bfs_root);
            while let Some(u) = q.pop_front() {
                order.push(u);
                for &(v, e_idx) in &tree_adj[u] {
                    if !visited[v] {
                        visited[v] = true;
                        bfs_parent[v] = Some((u, e_idx));
                        q.push_back(v);
                    }
                }
            }

            // Peel in reverse BFS order
            for &u in order.iter().rev() {
                if defect_work[u] {
                    if let Some((p, _e_idx)) = bfs_parent[u] {
                        defect_work[u] = false;
                        defect_work[p] = !defect_work[p];
                    } else if let Some(be) = b_edge_opt {
                        defect_work[u] = false;
                        if self.is_left_boundary_edge(be) {
                            left_parity = !left_parity;
                        }
                    }
                }
            }
        }

        left_parity
    }
}

pub struct MatchingGraph {
    pub dist: Vec<Vec<f64>>,
    pub to_left: Vec<f64>,
    pub to_right: Vec<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_noise_has_zero_syndrome_and_zero_parity() {
        for d in [3, 5, 7] {
            let code = PlanarSurfaceCode::new(d);
            let errs = vec![false; code.n_data];
            let (syn, lpar) = code.extract_syndrome(&errs);
            assert!(syn.iter().all(|&s| !s));
            assert!(!lpar);
            let w = code.edge_weights(0.005, WeightPrecision::Fp64);
            let mg = code.precompute_shortest_paths(&w);
            assert!(!code.decode_mwpm_parity(&syn, &mg));
            assert!(!code.decode_union_find_parity(&syn));
        }
    }

    #[test]
    fn all_single_qubit_errors_corrected_for_d3_d5_d7() {
        for d in [3, 5, 7] {
            let code = PlanarSurfaceCode::new(d);
            let w_uniform = vec![1.0; code.n_data];
            let mg = code.precompute_shortest_paths(&w_uniform);
            for q in 0..code.n_data {
                let mut errs = vec![false; code.n_data];
                errs[q] = true;
                let (syn, lpar) = code.extract_syndrome(&errs);
                assert_eq!(
                    code.decode_mwpm_parity(&syn, &mg),
                    lpar,
                    "MWPM failed single error q={q} at d={d}"
                );
                assert_eq!(
                    code.decode_union_find_parity(&syn),
                    lpar,
                    "UF failed single error q={q} at d={d}"
                );
            }
        }
    }

    #[test]
    fn all_weight2_errors_corrected_by_exact_mwpm_for_d5_and_d7() {
        for d in [5, 7] {
            let code = PlanarSurfaceCode::new(d);
            let w_uniform = vec![1.0; code.n_data];
            let mg = code.precompute_shortest_paths(&w_uniform);
            for q1 in 0..code.n_data {
                for q2 in (q1 + 1)..code.n_data {
                    let mut errs = vec![false; code.n_data];
                    errs[q1] = true;
                    errs[q2] = true;
                    let (syn, lpar) = code.extract_syndrome(&errs);
                    assert_eq!(
                        code.decode_mwpm_parity(&syn, &mg),
                        lpar,
                        "MWPM failed weight-2 ({q1}, {q2}) at d={d}"
                    );
                }
            }
        }
    }

    #[test]
    fn logical_error_rate_strictly_decreases_with_distance_below_threshold() {
        let p = 0.035;
        let shots = 8_000;
        let mut rates = Vec::new();
        for d in [3, 5, 7] {
            let code = PlanarSurfaceCode::new(d);
            let w = code.edge_weights(p, WeightPrecision::Fp64);
            let mg = code.precompute_shortest_paths(&w);
            let mut rng = XorShift64::new(42 + d as u64);
            let mut errs = vec![false; code.n_data];
            let mut logical_fails = 0usize;
            for _ in 0..shots {
                for q in 0..code.n_data {
                    errs[q] = rng.next_f64() < (p * code.noise_mult[q]).min(0.45);
                }
                let (syn, lpar) = code.extract_syndrome(&errs);
                if code.decode_mwpm_parity(&syn, &mg) != lpar {
                    logical_fails += 1;
                }
            }
            rates.push(logical_fails as f64 / shots as f64);
        }
        assert!(
            rates[0] > rates[1] && rates[1] > rates[2],
            "Expected strict error suppression P_L(3) > P_L(5) > P_L(7), got {rates:?}"
        );
    }

    #[test]
    fn int8_quantized_weights_preserve_high_decision_agreement_with_fp64() {
        let code = PlanarSurfaceCode::new(5);
        let p = 0.008;
        let mg64 = code.precompute_shortest_paths(&code.edge_weights(p, WeightPrecision::Fp64));
        let mg8 = code.precompute_shortest_paths(&code.edge_weights(p, WeightPrecision::Int8));
        let mut rng = XorShift64::new(999);
        let mut errs = vec![false; code.n_data];
        let mut agree = 0usize;
        let shots = 2_000;
        for _ in 0..shots {
            for q in 0..code.n_data {
                errs[q] = rng.next_f64() < (p * code.noise_mult[q]).min(0.45);
            }
            let (syn, _) = code.extract_syndrome(&errs);
            if code.decode_mwpm_parity(&syn, &mg64) == code.decode_mwpm_parity(&syn, &mg8) {
                agree += 1;
            }
        }
        assert!(
            (agree as f64 / shots as f64) > 0.995,
            "INT8 agreement too low: {agree}/{shots}"
        );
    }
}
