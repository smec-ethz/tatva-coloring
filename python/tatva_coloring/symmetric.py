"""Reusable structural coloring and portable recovery for real symmetric matrices."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from operator import index
from time import perf_counter
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

DEFAULT_ORDERINGS = (
    "natural",
    "largest_first",
    "smallest_last",
    "distance2_smallest_last",
)


def _readonly(value, dtype) -> NDArray:
    # Bytes-backed arrays cannot be made writeable again using setflags().
    array = np.asarray(value, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=dtype)


@dataclass(frozen=True)
class CandidateStatistics:
    """One candidate; ordering time is shared by methods using that ordering.

    Coloring time measures only the kernel. Total preparation time on the plan
    additionally includes validation, normalization, postprocessing and recovery
    compilation. Baseline ordering time is zero.
    """

    algorithm: str
    ordering: str
    recovery_method: str
    colors_before: int
    colors_after: int
    ordering_seconds: float
    coloring_seconds: float


@dataclass(frozen=True)
class SymmetricColoringPlan:
    """Immutable preparation result; numerical symmetry is a caller guarantee.

    ``B = A @ S`` has shape ``(n_dofs, n_colors)``. Each seed column is
    ``colors == c``; neutral color -1 contributes to no seed. Recovery returns
    values in this plan's full, sorted, deduplicated CSR, even for triangular
    inputs. These are assembled matrix entries, not duplicate assembly terms.

    Portable metadata (all indices are zero-based int64):

    * Direct reads: ``values[direct_positions] = B[source_rows, source_colors]``.
    * Substitution instructions are sliced by consecutive ``level_ptr`` entries.
      Read all ``residual[read_rows, read_colors]`` for a level, write the values
      to both ``edge_positions`` and ``edge_mirrors``, then scatter-add their
      negatives at ``(update_rows, update_colors)``. Repeated update destinations
      MUST accumulate. Start with a copy of B. Direct reads use the original B.
    * ``group_dofs[group_ptr[c]:group_ptr[c+1]]`` lists the DOFs in seed c.

    The metadata uses only gathers, scatters and additions/subtractions; callers
    may transfer it to JAX or another backend once per structural pattern.
    """

    n_dofs: int
    algorithm: str
    ordering: str
    recovery_method: str
    preparation_seconds: float
    candidate_stats: tuple[CandidateStatistics, ...]
    colors: NDArray[np.int32]
    row_ptr: NDArray[np.int64]
    col_idx: NDArray[np.int64]
    group_ptr: NDArray[np.int64]
    group_dofs: NDArray[np.int64]
    direct_positions: NDArray[np.int64]
    source_rows: NDArray[np.int64]
    source_colors: NDArray[np.int64]
    edge_positions: NDArray[np.int64]
    edge_mirrors: NDArray[np.int64]
    read_rows: NDArray[np.int64]
    read_colors: NDArray[np.int64]
    update_rows: NDArray[np.int64]
    update_colors: NDArray[np.int64]
    level_ptr: NDArray[np.int64]

    @property
    def n_colors(self) -> int:
        return len(self.group_ptr) - 1

    @property
    def recovery_metadata(self) -> Mapping[str, NDArray]:
        """Read-only mapping of the arrays defining numerical recovery."""
        names = (
            "direct_positions",
            "source_rows",
            "source_colors",
            "edge_positions",
            "edge_mirrors",
            "read_rows",
            "read_colors",
            "update_rows",
            "update_colors",
            "level_ptr",
        )
        return MappingProxyType({name: getattr(self, name) for name in names})

    def seed(self, color: int) -> NDArray[np.bool_]:
        """Allocate one boolean seed; neutral vertices are never seeded."""
        color = index(color)
        if not 0 <= color < self.n_colors:
            raise ValueError("color must lie in [0, n_colors)")
        seed = np.zeros(self.n_dofs, dtype=np.bool_)
        seed[self.group_dofs[self.group_ptr[color] : self.group_ptr[color + 1]]] = True
        return seed

    def seeds(self) -> list[NDArray[np.bool_]]:
        """Allocate all seeds, using O(n_dofs * n_colors) memory."""
        return [self.seed(c) for c in range(self.n_colors)]

    def recover(self, compressed: ArrayLike) -> NDArray:
        """Recover canonical CSR values from B without modifying B or this plan.

        Accepts real float32/float64 arrays, including noncontiguous arrays.
        Substitution uses floating-point subtraction and may amplify rounding
        error on cancellation-sensitive entries compared with direct recovery.
        """
        b = np.asarray(compressed)
        if b.shape != (self.n_dofs, self.n_colors):
            raise ValueError(
                f"compressed must have shape {(self.n_dofs, self.n_colors)}"
            )
        if b.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError("compressed must have dtype float32 or float64")
        values = np.empty(len(self.col_idx), dtype=b.dtype)
        values[self.direct_positions] = b[self.source_rows, self.source_colors]
        if len(self.edge_positions):
            residual = b.copy()
            for start, end in zip(self.level_ptr[:-1], self.level_ptr[1:]):
                level = slice(int(start), int(end))
                recovered = residual[self.read_rows[level], self.read_colors[level]]
                values[self.edge_positions[level]] = recovered
                values[self.edge_mirrors[level]] = recovered
                np.add.at(
                    residual,
                    (self.update_rows[level], self.update_colors[level]),
                    -recovered,
                )
        return values


def _indices(value: ArrayLike, name: str) -> NDArray[np.int64]:
    array = np.asarray(value)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size and array.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integers")
    if array.dtype.kind == "u" and array.size and array.max() > np.iinfo(np.int64).max:
        raise ValueError(f"{name} exceeds int64 index capacity")
    return np.ascontiguousarray(array, dtype=np.int64)


def prepare_symmetric_coloring(
    row_ptr: ArrayLike,
    col_idx: ArrayLike,
    n_dofs: int,
    *,
    method: Literal["auto", "star", "acyclic"] = "auto",
    orderings: Sequence[str] = DEFAULT_ORDERINGS,
    postprocessing: bool = True,
) -> SymmetricColoringPlan:
    """Prepare colors, seed groups and recovery for a real symmetric matrix.

    Full and triangular CSR patterns are accepted and normalized to full CSR.
    Every supplied coordinate is structural, including explicitly stored zeros.
    Omitted entries must stay zero for the entire lifetime of the plan. Rebuild
    when the pattern changes. No block structure, definiteness or invertibility
    is required. Numeric symmetry cannot be checked from a pattern.

    ``auto`` tries star/direct and acyclic/substitution with every ordering,
    minimizing active color count and preferring direct recovery on ties.
    Remaining ties follow orderings, then prefer star/acyclic over the streaming
    natural distance-2 baseline. That baseline always participates, including
    when natural is not requested. Explicit methods constrain the recovery
    family; the baseline also satisfies either family's coloring constraints.

    Postprocessing neutralizes whole unneeded color classes, retaining all
    colors required by structural diagonal entries. It cannot neutralize colors
    when every diagonal entry is present. No caller-provided block split is used.

    Preparation uses O(n_dofs + nnz) storage. Distance-2 smallest-last can be
    expensive around global constraints; use ``orderings=("largest_first",)``
    for cheaper preparation. Dense seed storage is allocated only on request.
    """
    start = perf_counter()
    n_dofs = index(n_dofs)
    if n_dofs < 0:
        raise ValueError("n_dofs must be nonnegative")
    if isinstance(orderings, str):
        raise TypeError("orderings must be a sequence of names, not a string")
    orders = tuple(orderings)
    if not orders or any(o not in DEFAULT_ORDERINGS for o in orders):
        raise ValueError(
            f"orderings must be a nonempty sequence drawn from {DEFAULT_ORDERINGS}"
        )
    if method not in ("auto", "star", "acyclic"):
        raise ValueError("method must be 'auto', 'star', or 'acyclic'")
    if not isinstance(postprocessing, (bool, np.bool_)):
        raise TypeError("postprocessing must be boolean")
    from ._tatva_coloring import _prepare_symmetric_coloring

    raw = _prepare_symmetric_coloring(
        _indices(row_ptr, "row_ptr"),
        _indices(col_idx, "col_idx"),
        n_dofs,
        method,
        list(orders),
        bool(postprocessing),
    )
    raw["candidate_stats"] = tuple(
        CandidateStatistics(*s) for s in raw["candidate_stats"]
    )
    for field in fields(SymmetricColoringPlan):
        if isinstance(raw.get(field.name), np.ndarray):
            raw[field.name] = _readonly(
                raw[field.name], np.int32 if field.name == "colors" else np.int64
            )
    raw["preparation_seconds"] = perf_counter() - start
    return SymmetricColoringPlan(n_dofs=n_dofs, **raw)
