"""Coloring oracles and numerical round trips, independent of native bookkeeping."""

import dataclasses
import itertools
import unittest

import numpy as np
from tatva_coloring import distance2_colors, prepare_symmetric_coloring
from tatva_coloring.symmetric import DEFAULT_ORDERINGS


def csr(pattern):
    rows, cols = np.nonzero(pattern)
    return np.r_[0, np.cumsum(np.bincount(rows, minlength=len(pattern)))], cols.astype(
        np.int64
    )


def matrix_from_values(plan, values):
    matrix = np.zeros((plan.n_dofs, plan.n_dofs), dtype=values.dtype)
    matrix[np.repeat(np.arange(plan.n_dofs), np.diff(plan.row_ptr)), plan.col_idx] = (
        values
    )
    return matrix


def validate_colors(pattern, colors, star):
    n = len(pattern)
    adjacency = [set(np.flatnonzero(pattern[v])) - {v} for v in range(n)]
    for a in range(n):
        for b in adjacency[a]:
            assert colors[a] != colors[b]
    if star:
        for a in range(n):
            for b in adjacency[a]:
                for c in adjacency[b] - {a}:
                    for d in adjacency[c] - {a, b}:
                        assert colors[a] != colors[c] or colors[b] != colors[d]
    else:
        for x, y in itertools.combinations(set(colors), 2):
            visited = set()

            def dfs(v, parent, visited=visited, x=x, y=y):
                assert v not in visited, "two-colored cycle"
                visited.add(v)
                for w in adjacency[v]:
                    if w != parent and colors[w] in (x, y):
                        dfs(w, v)

            for v in range(n):
                if colors[v] in (x, y) and v not in visited:
                    dfs(v, -1)


class TestSymmetricColoring(unittest.TestCase):
    def roundtrip(self, pattern, method="auto", dtype=np.float64, **kwargs):
        ptr, cols = csr(pattern)
        plan = prepare_symmetric_coloring(
            ptr, cols, len(pattern), method=method, **kwargs
        )
        rng = np.random.default_rng(104)
        for _ in range(2):
            a = rng.normal(size=pattern.shape)
            a = ((a + a.T) * pattern).astype(dtype)
            seeds = (
                np.column_stack(plan.seeds())
                if plan.n_colors
                else np.zeros((len(a), 0), bool)
            )
            b = a @ seeds
            before = b.copy()
            recovered = plan.recover(b)
            np.testing.assert_array_equal(b, before)
            self.assertEqual(recovered.dtype, dtype)
            np.testing.assert_allclose(
                matrix_from_values(plan, recovered),
                a,
                rtol=2e-5 if dtype == np.float32 else 1e-12,
                atol=2e-6 if dtype == np.float32 else 1e-12,
            )
        self.assertEqual(plan.colors.dtype, np.int32)
        self.assertEqual(plan.row_ptr.dtype, np.int64)
        self.assertEqual(len(plan.group_dofs), np.count_nonzero(plan.colors >= 0))
        for c in range(plan.n_colors):
            np.testing.assert_array_equal(plan.seed(c), plan.colors == c)
        covered = np.r_[plan.direct_positions, plan.edge_positions, plan.edge_mirrors]
        np.testing.assert_array_equal(np.sort(covered), np.arange(len(plan.col_idx)))
        baseline = distance2_colors(plan.row_ptr, plan.col_idx, len(a))
        self.assertLessEqual(
            plan.n_colors, int(baseline.max()) + 1 if len(baseline) else 0
        )
        if not kwargs.get("postprocessing", True):
            validate_colors(pattern, plan.colors, plan.recovery_method == "direct")
        return plan

    def test_exhaustive_small_graph_roundtrips(self):
        n = 4
        pairs = list(itertools.combinations(range(n), 2))
        for mask in range(1 << len(pairs)):
            for diagonal in (False, True):
                pattern = np.eye(n, dtype=bool) if diagonal else np.zeros((n, n), bool)
                for k, (a, b) in enumerate(pairs):
                    if mask & (1 << k):
                        pattern[a, b] = pattern[b, a] = True
                for method in ("star", "acyclic", "auto"):
                    for post in (False, True):
                        with self.subTest(
                            mask=mask, diagonal=diagonal, method=method, post=post
                        ):
                            self.roundtrip(pattern, method, postprocessing=post)

    def test_random_graphs_permutations_and_diagonals(self):
        rng = np.random.default_rng(733)
        for n in (7, 13, 25, 40):
            for probability in (0.05, 0.2, 0.7):
                upper = np.triu(rng.random((n, n)) < probability)
                pattern = upper | upper.T
                for method in ("star", "acyclic", "auto"):
                    for post in (False, True):
                        self.roundtrip(pattern, method, np.float32, postprocessing=post)
                perm = rng.permutation(n)
                self.roundtrip(pattern[np.ix_(perm, perm)])

    def test_empty_isolated_diagonal_and_clique(self):
        for n in (0, 1, 8):
            for pattern in (
                np.zeros((n, n), bool),
                np.eye(n, dtype=bool),
                np.ones((n, n), bool),
            ):
                self.roundtrip(pattern)
        empty = prepare_symmetric_coloring([0, 0, 0], [], 2)
        self.assertEqual(empty.n_colors, 0)
        np.testing.assert_array_equal(empty.colors, [-1, -1])
        self.assertEqual(self.roundtrip(np.eye(8, dtype=bool)).n_colors, 1)
        self.assertEqual(self.roundtrip(np.ones((8, 8), bool)).n_colors, 8)

    def test_arrowhead_and_kkt_color_reduction(self):
        pattern = np.eye(20, dtype=bool)
        pattern[0, :] = pattern[:, 0] = True
        star = self.roundtrip(pattern, "star")
        self.assertEqual(star.n_colors, 2)
        baseline = distance2_colors(star.row_ptr, star.col_idx, 20)
        self.assertEqual(int(baseline.max()) + 1, 20)
        # One global multiplier, coupled to every primal DOF. Never block diagonal.
        kkt = pattern.copy()
        kkt[0, 0] = False
        for method in ("star", "acyclic", "auto"):
            plan = self.roundtrip(kkt, method)
            self.assertLess(plan.n_colors, 20)
        # A pure saddle-point star allows the spokes' whole color to be omitted.
        zero_diag = pattern.copy()
        np.fill_diagonal(zero_diag, False)
        self.assertEqual(self.roundtrip(zero_diag, "star").n_colors, 1)

    def test_stiffness_and_overlapping_global_constraints(self):
        # Dense local element couplings for a 2-DOF/node spring/truss mesh.
        nx, ny, dofs = 4, 3, 2
        n = nx * ny * dofs
        stiffness = np.zeros((n, n), bool)
        for y in range(ny - 1):
            for x in range(nx - 1):
                nodes = [
                    y * nx + x,
                    y * nx + x + 1,
                    (y + 1) * nx + x,
                    (y + 1) * nx + x + 1,
                ]
                local = [dofs * node + d for node in nodes for d in range(dofs)]
                stiffness[np.ix_(local, local)] = True
        self.roundtrip(stiffness)
        kkt = np.zeros((n + 3, n + 3), bool)
        kkt[:n, :n] = stiffness
        for c, indices in enumerate((range(n), range(0, n, 2), range(1, n, 3))):
            kkt[n + c, list(indices)] = kkt[list(indices), n + c] = True
        permutation = np.random.default_rng(11).permutation(n + 3)
        for method in ("star", "acyclic", "auto"):
            for p in (kkt, kkt[np.ix_(permutation, permutation)]):
                self.roundtrip(p, method)
        kkt[n:, n:] = np.eye(3, dtype=bool)  # Stabilized multiplier diagonal.
        self.roundtrip(kkt)

    def test_substitution_levels_and_repeated_updates(self):
        # Bipartite tree with branches at multiple depths; acyclic takes 2 colors,
        # star needs >=3. Leaves cause multiple updates to shared parent residuals.
        n = 15
        pattern = np.eye(n, dtype=bool)
        for v in range(1, n):
            parent = (v - 1) // 2
            pattern[v, parent] = pattern[parent, v] = True
        plan = self.roundtrip(pattern, "acyclic", orderings=("natural",))
        self.assertEqual(plan.n_colors, 2)
        self.assertEqual(plan.recovery_method, "substitution")
        self.assertGreater(len(plan.level_ptr), 2)
        self.assertGreater(len(plan.edge_positions), 0)
        repeated = False
        for a, b in zip(plan.level_ptr[:-1], plan.level_ptr[1:]):
            updates = list(zip(plan.update_rows[a:b], plan.update_colors[a:b]))
            repeated |= len(set(updates)) < len(updates)
        self.assertTrue(repeated)

    def test_singular_stiffness_indefinite_kkt_and_mixed_scale(self):
        # Assemble a free chain of linear springs: K is singular with a rigid mode.
        n = 14
        k = np.zeros((n, n))
        for v in range(n - 1):
            local = np.array([[1.0, -1.0], [-1.0, 1.0]]) * 2.0 ** (v % 7 - 3)
            k[v : v + 2, v : v + 2] += local
        np.testing.assert_array_equal(k @ np.ones(n), np.zeros(n))
        c = np.vstack([np.ones(n), np.ones(n)])  # Redundant global constraints.
        kkt = np.block([[k, c.T], [c, np.zeros((2, 2))]])
        self.assertLess(np.linalg.eigvalsh(kkt).min(), 0)
        self.assertLess(np.linalg.matrix_rank(kkt), n + 2)
        for a in (k, kkt):
            for method in ("star", "acyclic", "auto"):
                plan = prepare_symmetric_coloring(*csr(a != 0), len(a), method=method)
                for dtype in (np.float32, np.float64):
                    # Power-of-two element values make exact arithmetic possible
                    # even though magnitudes differ by several orders.
                    seeds = np.column_stack(plan.seeds())
                    recovered = matrix_from_values(
                        plan, plan.recover(a.astype(dtype) @ seeds)
                    )
                    np.testing.assert_array_equal(recovered, a.astype(dtype))

    def test_portable_metadata_under_jax_jit(self):
        try:
            import jax
            import jax.numpy as jnp
        except ImportError:
            self.skipTest("JAX is optional; the NumPy-only CI does not require it")
        n = 15
        pattern = np.eye(n, dtype=bool)
        for v in range(1, n):
            pattern[v, (v - 1) // 2] = pattern[(v - 1) // 2, v] = True

        def make_recover(plan):
            meta = {
                key: jnp.asarray(value) for key, value in plan.recovery_metadata.items()
            }
            levels = list(zip(plan.level_ptr[:-1], plan.level_ptr[1:]))

            @jax.jit
            def recover(b):
                values = jnp.zeros(len(plan.col_idx), dtype=b.dtype)
                values = values.at[meta["direct_positions"]].set(
                    b[meta["source_rows"], meta["source_colors"]]
                )
                residual = b
                for start, end in levels:
                    level = slice(int(start), int(end))
                    recovered = residual[
                        meta["read_rows"][level], meta["read_colors"][level]
                    ]
                    values = values.at[meta["edge_positions"][level]].set(recovered)
                    values = values.at[meta["edge_mirrors"][level]].set(recovered)
                    residual = residual.at[
                        meta["update_rows"][level], meta["update_colors"][level]
                    ].add(-recovered)
                return values

            return recover

        for method in ("star", "acyclic"):
            plan = prepare_symmetric_coloring(*csr(pattern), n, method=method)
            recover = make_recover(plan)
            a = pattern.astype(np.float32)
            b = a @ np.column_stack(plan.seeds())
            np.testing.assert_array_equal(
                np.asarray(recover(jnp.asarray(b))), a[np.nonzero(pattern)]
            )

    def test_legacy_distance2_and_seeds_compatibility(self):
        from tatva_coloring import distance2_color_and_seeds

        pattern = np.eye(8, dtype=bool)
        for v in range(7):
            pattern[v, v + 1] = pattern[v + 1, v] = True
        ptr, col = csr(pattern)
        colors, seeds = distance2_color_and_seeds(ptr, col, 8)
        np.testing.assert_array_equal(colors, distance2_colors(ptr, col, 8))
        self.assertEqual(colors.dtype, np.int32)
        self.assertEqual(len(seeds), int(colors.max()) + 1)
        for c, seed in enumerate(seeds):
            np.testing.assert_array_equal(seed, colors == c)

    def test_storage_normalization_and_noncontiguous_arrays(self):
        pattern = np.eye(6, dtype=bool)
        pattern[1, 4] = pattern[4, 1] = pattern[0, 5] = pattern[5, 0] = True
        reference = self.roundtrip(pattern)
        for stored in (pattern, np.triu(pattern), np.tril(pattern)):
            ptr = [0]
            col = []
            for row in stored:
                entries = list(np.flatnonzero(row))[::-1]
                col.extend(entries + entries)
                ptr.append(len(col))
            pbuffer = np.zeros(len(ptr) * 2, dtype=np.int64)
            cbuffer = np.zeros(len(col) * 2, dtype=np.int32)
            pbuffer[::2], cbuffer[::2] = ptr, col
            plan = prepare_symmetric_coloring(pbuffer[::2], cbuffer[::2], 6)
            for name in ("colors", "row_ptr", "col_idx"):
                np.testing.assert_array_equal(
                    getattr(plan, name), getattr(reference, name)
                )
        b = np.ones((6, reference.n_colors * 2), dtype=np.float64)[:, ::2]
        reference.recover(b)

    def test_determinism_metadata_and_selection(self):
        pattern = np.eye(12, dtype=bool)
        for a in range(11):
            pattern[a, a + 1] = pattern[a + 1, a] = True
        ptr, col = csr(pattern)
        a = prepare_symmetric_coloring(ptr, col, 12)
        b = prepare_symmetric_coloring(ptr, col, 12)
        self.assertEqual(a.n_colors, min(s.colors_after for s in a.candidate_stats))
        if any(
            s.colors_after == a.n_colors and s.recovery_method == "direct"
            for s in a.candidate_stats
        ):
            self.assertEqual(a.recovery_method, "direct")
        for field in dataclasses.fields(a):
            value = getattr(a, field.name)
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(value, getattr(b, field.name))
                self.assertFalse(value.flags.writeable)
                with self.assertRaises(ValueError):
                    value.setflags(write=True)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            a.algorithm = "changed"
        with self.assertRaises(TypeError):
            a.recovery_metadata["level_ptr"] = np.array([0])
        self.assertEqual(len(a.candidate_stats), 1 + 2 * len(DEFAULT_ORDERINGS))
        with self.assertRaises(ValueError):
            a.seed(-1)
        with self.assertRaises(ValueError):
            a.seed(a.n_colors)

    def test_validation(self):
        bad = [
            ([0], [], 1),
            ([1, 1], [], 1),
            ([0, -1], [], 1),
            ([0, 2, 1], [0], 2),
            ([0, 2], [0], 1),
            ([0, 1], [-1], 1),
            ([0, 1], [1], 1),
            ([0], [], -1),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(ValueError):
                prepare_symmetric_coloring(*args)
        for ptr, col in (([0.0, 1.0], [0]), ([0, 1], [0.5]), ([0, 1], [True])):
            with self.assertRaises(TypeError):
                prepare_symmetric_coloring(ptr, col, 1)
        with self.assertRaises(ValueError):
            prepare_symmetric_coloring([[0, 0]], [], 1)
        with self.assertRaises(ValueError):
            prepare_symmetric_coloring(
                [0, 1], np.array([2**64 - 1], dtype=np.uint64), 1
            )
        for kwargs in (
            {"method": "unknown"},
            {"orderings": ()},
            {"orderings": ("unknown",)},
            {"orderings": "natural"},
            {"postprocessing": 1},
        ):
            with self.assertRaises((ValueError, TypeError)):
                prepare_symmetric_coloring([0, 0], [], 1, **kwargs)
        plan = prepare_symmetric_coloring([0, 1], [0], 1)
        with self.assertRaises(ValueError):
            plan.recover(np.zeros((2, 1)))
        for dtype in (np.int64, np.complex128):
            with self.assertRaises(TypeError):
                plan.recover(np.zeros((1, 1), dtype=dtype))


if __name__ == "__main__":
    unittest.main()
