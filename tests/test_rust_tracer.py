import unittest
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sps

from tatva_coloring import trace_jaxpr_to_csr


class TestRustTracer(unittest.TestCase):
    def test_rust_tracer_simple_mul(self):
        def energy(u):
            # u is shape (4,)
            # E = u[0]*u[1] + sin(u[2]) + u[3]**2
            return u[0] * u[1] + jnp.sin(u[2]) + u[3] ** 2

        u0 = jnp.array([1.0, 2.0, 3.0, 4.0])
        closed_jaxpr = jax.make_jaxpr(energy)(u0)

        csr = trace_jaxpr_to_csr(closed_jaxpr, n_dofs=4)
        self.assertIsInstance(csr, sps.csr_matrix)
        self.assertEqual(csr.shape, (4, 4))

        dense = csr.toarray()
        self.assertTrue(dense[0, 1])
        self.assertTrue(dense[1, 0])
        self.assertTrue(dense[2, 2])
        self.assertTrue(dense[3, 3])
        self.assertFalse(dense[0, 2])

    def test_rust_tracer_dot_product(self):
        def energy(u):
            A = jnp.array([[2.0, 0.5], [0.5, 3.0]])
            return jnp.dot(u, jnp.dot(A, u))

        u0 = jnp.array([1.0, 2.0])
        closed_jaxpr = jax.make_jaxpr(energy)(u0)

        csr = trace_jaxpr_to_csr(closed_jaxpr, n_dofs=2)
        self.assertEqual(csr.shape, (2, 2))
        dense = csr.toarray()
        self.assertTrue(dense[0, 1])
        self.assertTrue(dense[1, 0])


if __name__ == "__main__":
    unittest.main()
