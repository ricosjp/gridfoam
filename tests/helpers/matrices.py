"""Synthetic sparse systems used by linear-algebra tests."""

from __future__ import annotations

import torch
from torch import Tensor

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.ldu import LduSystem


def five_point_matrix(
    grid: AxisProjectedGrid,
    *,
    skew: float = 0.0,
    diagonal_shift: float = 2.0,
    source: Tensor | None = None,
    shape: tuple[int, ...] = (),
) -> FvMatrix:
    """Build a five-point operator with unit off-diagonal coupling.

    Each single internal face couples its two cells with ``-1 - skew``
    in the upper and ``-1 + skew`` in the lower coefficient. The diagonal
    is the number of single-face neighbours plus ``diagonal_shift``, so a
    positive shift makes the operator strictly diagonally dominant.

    Parameters
    ----------
    grid : AxisProjectedGrid
        Grid that defines the sparsity pattern.
    skew : float, optional
        Antisymmetric part of the off-diagonal coefficients.
    diagonal_shift : float, optional
        Value added to the neighbour count on the diagonal.
    source : torch.Tensor, optional
        Cell source, shape ``[C]``. Defaults to ``sin(3 x) + 0.5``.
    shape : tuple of int, optional
        Component shape. ``(n,)`` scales the source by ``1, ..., n``.

    Returns
    -------
    FvMatrix
        Matrix with no boundary contributions.
    """
    internal = grid.internal
    opts = {"dtype": grid.dtype, "device": grid.device}
    ones = torch.ones(internal.num_single_faces, **opts)
    degree = (
        torch.zeros(grid.num_cells, **opts)
        .index_add(0, internal.owner_s, ones)
        .index_add(0, internal.neighbour_s, ones)
    )
    upper = torch.zeros(grid.num_internal_faces, **opts)
    lower = torch.zeros(grid.num_internal_faces, **opts)
    upper[internal.single_idx] = -1.0 - skew
    lower[internal.single_idx] = -1.0 + skew
    if source is None:
        source = torch.sin(3.0 * grid.cell_centers[:, 0]) + 0.5
    if shape:
        source = source[:, None] * torch.arange(1, shape[0] + 1, **opts)
    return FvMatrix(grid, degree + diagonal_shift, upper, lower, source)


def dense_ldu(system: LduSystem) -> Tensor:
    """Assemble ``system`` into a dense matrix.

    Repeated face addresses are accumulated, and the result stays
    differentiable with respect to the system coefficients.

    Parameters
    ----------
    system : LduSystem
        Sparse system in lower-diagonal-upper form.

    Returns
    -------
    torch.Tensor
        Dense matrix, shape ``[C, C]``.
    """
    dense = torch.diag(system.diag).index_put(
        (system.upper_addr, system.lower_addr), system.lower, accumulate=True
    )
    return dense.index_put(
        (system.lower_addr, system.upper_addr), system.upper, accumulate=True
    )
