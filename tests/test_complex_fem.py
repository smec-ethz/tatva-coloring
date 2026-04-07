import unittest

import jax
import jax.numpy as jnp
import scipy.sparse as sps
from tatva_coloring import trace_jaxpr_to_csr


class TestFEMPotentials(unittest.TestCase):
    def test_spring_mesh_potential(self):
        # 1D or 2D spring element potential
        # N nodes in a chain, each node has 2 DOFs (u_x, u_y)
        # Total DOFs = 2 * N
        n_nodes = 50
        n_dofs = 2 * n_nodes

        def spring_energy(u):
            # u shape (n_dofs,)
            u_reshaped = u.reshape((n_nodes, 2))
            diffs = u_reshaped[1:] - u_reshaped[:-1]
            lengths = jnp.sqrt(jnp.sum(diffs**2, axis=1) + 1e-6)
            return jnp.sum((lengths - 1.0) ** 2)

        u0 = jnp.arange(n_dofs, dtype=jnp.float32) * 0.1
        closed_jaxpr = jax.make_jaxpr(spring_energy)(u0)

        csr = trace_jaxpr_to_csr(closed_jaxpr, n_dofs=n_dofs)
        self.assertIsInstance(csr, sps.csr_matrix)
        self.assertEqual(csr.shape, (n_dofs, n_dofs))

        # Check block diagonal coupling: node i should couple with node i and node i+1
        dense = csr.toarray()
        for i in range(n_nodes - 1):
            dofs_i = [2 * i, 2 * i + 1]
            dofs_next = [2 * (i + 1), 2 * (i + 1) + 1]
            # Self coupling
            for r in dofs_i:
                for c in dofs_i:
                    self.assertTrue(dense[r, c], f"Node {i} DOFs should self-couple")
            # Neighbor coupling
            for r in dofs_i:
                for c in dofs_next:
                    self.assertTrue(
                        dense[r, c], f"Node {i} and Node {i + 1} should couple"
                    )

    def test_large_system_trace_speed(self):
        # Medium-large system with N_dofs = 10,000
        n_dofs = 10000

        def hyperelastic_potential(u):
            # Elementwise non-linear energy sum over 10,000 DOFs
            v1 = u[: n_dofs // 2]
            v2 = u[n_dofs // 2 :]
            return jnp.sum(jnp.exp(v1 * v2) + jnp.sin(v1 + v2))

        u0 = jnp.ones(n_dofs, dtype=jnp.float32)
        closed_jaxpr = jax.make_jaxpr(hyperelastic_potential)(u0)

        import time

        t0 = time.perf_counter()
        csr = trace_jaxpr_to_csr(closed_jaxpr, n_dofs=n_dofs)
        t1 = time.perf_counter()

        self.assertEqual(csr.shape, (n_dofs, n_dofs))
        print(
            f"\n[Performance] Traced {n_dofs} DOFs JAXPR graph in {(t1 - t0) * 1000:.2f} ms"
        )


if __name__ == "__main__":
    unittest.main()
