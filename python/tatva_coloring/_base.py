"""
Python package wrapper for the `_tatva_coloring` native extension.

Provides lightweight typing hints and user-facing docs when importing
`tatva_coloring` from Python. The compiled extension lives in `_tatva_coloring`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

try:
    from ._tatva_coloring import (  # ty: ignore[unresolved-import]
        debug_trace_hessian_sparsity as _debug_trace_hessian_sparsity,
    )
    from ._tatva_coloring import (  # ty:ignore[unresolved-import]
        distance2_color_and_seeds as _distance2_color_and_seeds_ext,
    )
    from ._tatva_coloring import (  # ty:ignore[unresolved-import]
        distance2_colors as _distance2_colors_ext,
    )
    from ._tatva_coloring import (  # ty: ignore[unresolved-import]
        parse_and_print_jaxpr as _parse_and_print_jaxpr,
    )
    from ._tatva_coloring import (  # ty: ignore[unresolved-import]
        trace_hessian_sparsity as _trace_hessian_sparsity,
    )
except ImportError:
    _distance2_color_and_seeds_ext = None
    _distance2_colors_ext = None
    _parse_and_print_jaxpr = None
    _trace_hessian_sparsity = None
    _debug_trace_hessian_sparsity = None


__all__ = [
    "distance2_color_and_seeds",
    "distance2_colors",
    "trace_jaxpr_to_csr",
    "TracerDebugState",
    "debug_trace",
]


def distance2_color_and_seeds(
    row_ptr: NDArray[np.int64], col_idx: NDArray[np.int64], n_dofs: int
) -> tuple[NDArray[np.int32], list[NDArray[np.bool_]]]:
    """Color a sparse matrix's distance-2 graph and emit colors and seed vectors.

    Parameters
    ----------
    row_ptr : NDArray[int64]
        CSR row pointers of size `(n_dofs + 1,)`.
    col_idx : NDArray[int64]
        CSR column indices of size `(nnz,)`.
    n_dofs : int
        Number of degrees of freedom (matrix dimension).

    Returns
    -------
    tuple[NDArray[int32], list[NDArray[bool]]]
        A 2-tuple containing:
        - `colors`: 1D array of assigned color indices (1-based) per DOF.
        - `seeds`: list of boolean seed vectors (one 1D array per color).
    """
    if _distance2_color_and_seeds_ext is None:
        raise RuntimeError("Native extension `_tatva_coloring` is not compiled.")
    row_ptr_arr = np.asarray(row_ptr, dtype=np.int64)
    col_idx_arr = np.asarray(col_idx, dtype=np.int64)
    return _distance2_color_and_seeds_ext(row_ptr_arr, col_idx_arr, n_dofs)


def distance2_colors(
    row_ptr: NDArray[np.int64], col_idx: NDArray[np.int64], n_dofs: int
) -> NDArray[np.int32]:
    """Compute distance-2 colors for a CSR sparse matrix.

    Parameters
    ----------
    row_ptr : NDArray[int64]
        CSR row pointers of size `(n_dofs + 1,)`.
    col_idx : NDArray[int64]
        CSR column indices of size `(nnz,)`.
    n_dofs : int
        Number of degrees of freedom (matrix dimension).

    Returns
    -------
    NDArray[int32]
        1D array of assigned color indices (1-based) per DOF.
    """
    if _distance2_colors_ext is None:
        raise RuntimeError("Native extension `_tatva_coloring` is not compiled.")
    row_ptr_arr = np.asarray(row_ptr, dtype=np.int64)
    col_idx_arr = np.asarray(col_idx, dtype=np.int64)
    return _distance2_colors_ext(row_ptr_arr, col_idx_arr, n_dofs)


def trace_jaxpr_to_csr(
    closed_jaxpr,
    n_dofs: int,
    full_symmetric: bool = True,
    first_n: list[int] | None = None,
    debug: bool = False,
):
    """Trace a ClosedJaxpr and return a SciPy CSR sparse matrix of structural sparsity pattern.

    Args:
        closed_jaxpr: JAX ClosedJaxpr AST object.
        n_dofs: Number of input degrees of freedom.
        full_symmetric: Whether to include lower and upper triangular coordinate pairs.
        first_n: Optional list of equation indices [outer_idx, inner_idx, ...] to halt execution early for debugging.
        debug: Whether to print step-by-step equation execution tracing logs.

    Returns:
        csr_matrix: scipy.sparse.csr_matrix containing boolean sparsity pattern.
    """
    import scipy.sparse as sps

    from .jaxpr import export_jaxpr_to_json

    if first_n is None:
        first_n = []

    json_str = export_jaxpr_to_json(closed_jaxpr)
    rows, cols = _trace_hessian_sparsity(json_str, full_symmetric, first_n, debug)
    data = np.ones(len(rows), dtype=bool)

    return sps.coo_matrix(
        (data, (rows, cols)),
        shape=(n_dofs, n_dofs),
        dtype=bool,
    ).tocsr()


class TracerDebugState:
    """Holds internal environment variables and accumulator state after stepping to a first_n limit."""

    def __init__(self, raw_dict: dict, n_dofs: int):
        self._raw = raw_dict
        self.n_dofs = n_dofs
        self.vars = raw_dict["vars"]
        self.raw_pairs_count = raw_dict["accumulator"]["raw_pairs_count"]

    @property
    def accumulator_csr(self):
        """Returns the accumulated coupling sparsity pattern as a SciPy CSR sparse matrix."""
        import scipy.sparse as sps

        rows = self._raw["accumulator"]["rows"]
        cols = self._raw["accumulator"]["cols"]
        data = np.ones(len(rows), dtype=bool)
        return sps.coo_matrix(
            (data, (rows, cols)),
            shape=(self.n_dofs, self.n_dofs),
            dtype=bool,
        ).tocsr()

    def get_var_d1(self, var_id: int) -> list[list[int]]:
        """Returns the list of 1st-order dependency sets (d1) for each element of variable var_id."""
        if var_id not in self.vars:
            raise KeyError(f"VarId {var_id} not present in active environment.")
        return self.vars[var_id]["d1"]

    def get_var_shape(self, var_id: int) -> list[int]:
        """Returns the shape of variable var_id."""
        if var_id not in self.vars:
            raise KeyError(f"VarId {var_id} not present in active environment.")
        return self.vars[var_id]["shape"]

    def summary(self):
        """Prints a human-readable summary of the current debug state."""
        print(f"=== Tracer Debug State Summary (n_dofs={self.n_dofs}) ===")
        print(f"  Active Variables in Env : {len(self.vars)}")
        print(f"  Accumulator Raw Pairs   : {self.raw_pairs_count}")
        print(f"  Accumulator Unique Pairs : {len(self._raw['accumulator']['rows'])}")


def debug_trace(
    closed_jaxpr,
    n_dofs: int,
    first_n: list[int] | None = None,
    full_symmetric: bool = True,
) -> TracerDebugState:
    """Executes a ClosedJaxpr up to first_n equation limit and returns an inspectable TracerDebugState object.

    Args:
        closed_jaxpr: JAX ClosedJaxpr AST object.
        n_dofs: Number of input degrees of freedom.
        first_n: Optional list of equation indices [outer_idx, inner_idx, ...] to halt execution early.
        full_symmetric: Whether to include symmetric mirror pairs (j, i) in the accumulator.

    Returns:
        TracerDebugState: Object allowing inspection of var shapes, d1 sets, and accumulator sparsity.
    """
    from .jaxpr import export_jaxpr_to_json

    if _debug_trace_hessian_sparsity is None:
        raise RuntimeError("Native extension `_tatva_coloring` is not compiled.")

    if first_n is None:
        first_n = []

    json_str = export_jaxpr_to_json(closed_jaxpr)
    raw_dict = _debug_trace_hessian_sparsity(json_str, first_n, full_symmetric)
    return TracerDebugState(raw_dict, n_dofs)
