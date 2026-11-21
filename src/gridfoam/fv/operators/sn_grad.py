"""Surface-normal gradient, OpenFOAM ``fvc::snGrad``.

On this grid the owner--neighbour line is orthogonal except at 2:1
hanging faces.  ``orthogonal`` uses ``1/|C_N - C_O|``.  ``uncorrected``
uses ``1/|n · d|``.  ``corrected`` adds the hanging-face correction.
``limited`` scales that correction by the OpenFOAM coefficient in
``[0, 1]``.  Boundary faces use the linearisation stored by
``correct_boundary``.
"""

from __future__ import annotations

from typing import override

import torch
from jaxtyping import Float, Int
from torch import Tensor

from gridfoam.core.fields.boundary import require_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.interfaces import ISnGradOperator
from gridfoam.fv.interpolate.weights import sn_grad_hanging_correction
from gridfoam.fv.operators.grad import grad
from gridfoam.meta.enums import GradScheme, SnGradScheme
from gridfoam.utils.broadcast import broadcast_to
from gridfoam.utils.dimensions import dimLength
from gridfoam.utils.safe import small_like


def internal_delta(grid: IGrid, scheme: SnGradScheme) -> Float[Tensor, " Fs"]:
    """Delta coefficient on single-sided faces.

    ``orthogonal`` is ``1/|d|``.  Every other scheme is the uncorrected
    coefficient ``1/|n · d|`` already stored on the grid.

    Parameters
    ----------
    grid : IGrid
        Grid supplying cell centres and the stored delta coefficients.
    scheme : SnGradScheme
        Surface-normal scheme that selects the coefficient.

    Returns
    -------
    Tensor
        Delta coefficient on single-sided faces, shape ``(Fs,)``.
    """
    internal = grid.internal
    if scheme is not SnGradScheme.ORTHOGONAL:
        return internal.delta_coeffs_s
    separation = (
        grid.cell_centers[internal.neighbour_s]
        - grid.cell_centers[internal.owner_s]
    )
    distance = torch.linalg.vector_norm(separation, dim=1)
    return 1.0 / distance


def internal_correction(
    field: CellField, scheme: SnGradScheme, *, coeff: float = 0.5
) -> Float[Tensor, " Fs *s"]:
    """Explicit non-orthogonal addition on single-sided faces.

    Zero for ``orthogonal`` and ``uncorrected``, and on meshes without
    hanging faces.  ``limited`` multiplies the corrected term by
    ``min(1, coeff |snGrad| / ((1 - coeff) |corr| + SMALL))``.

    Parameters
    ----------
    field : CellField
        Cell field whose values and, when needed, gradient are read.
    scheme : SnGradScheme
        Surface-normal scheme that selects the correction.
    coeff : float, optional
        Limiter coefficient in ``[0, 1]`` when ``scheme`` is ``limited``.

    Returns
    -------
    Tensor
        Explicit correction on single-sided faces, shape ``(Fs, *s)``.

    Raises
    ------
    ValueError
        If ``scheme`` is ``limited`` and ``coeff`` is outside ``[0, 1]``.
    """
    internal = field.grid.internal
    difference = field.data[internal.neighbour_s] - field.data[internal.owner_s]
    if scheme is SnGradScheme.LIMITED and not 0.0 <= coeff <= 1.0:
        raise ValueError("limited snGrad coefficient must be in [0, 1]")
    corr = torch.zeros_like(difference)
    if (
        scheme in (SnGradScheme.ORTHOGONAL, SnGradScheme.UNCORRECTED)
        or internal.num_hanging_faces == 0
    ):
        return corr
    gradient = grad(field, GradScheme.GAUSS_LINEAR)
    hanging = sn_grad_hanging_correction(field.grid, gradient)
    corr = corr.index_copy(0, internal.hang_idx, hanging)
    if scheme is not SnGradScheme.LIMITED:
        return corr
    uncorrected = broadcast_to(internal.delta_coeffs_s, difference) * difference
    limiter = _limit_sn_grad_correction(uncorrected, corr, coeff)
    return broadcast_to(limiter, corr) * corr


class SnGrad(ISnGradOperator):
    """Surface-normal derivative and its non-orthogonal correction."""

    def __init__(self, scheme: SnGradScheme, *, coeff: float = 0.5) -> None:
        self.scheme = scheme
        self.coeff = coeff

    @override
    def evaluate(self, field: CellField) -> FaceField:
        scheme, coeff = self.scheme, self.coeff
        grid = field.grid
        internal = grid.internal
        delta = internal_delta(
            grid,
            SnGradScheme.ORTHOGONAL
            if scheme is SnGradScheme.ORTHOGONAL
            else SnGradScheme.UNCORRECTED,
        )
        difference = (
            field.data[internal.neighbour_s] - field.data[internal.owner_s]
        )
        single = broadcast_to(delta, difference) * difference
        single = single + internal_correction(field, scheme, coeff=coeff)
        boundary = _boundary_sn_grad(field)
        return boundary.with_single(single)


def sn_grad(
    field: CellField,
    scheme: SnGradScheme = SnGradScheme.CORRECTED,
    *,
    coeff: float = 0.5,
) -> FaceField:
    """Surface-normal gradient on single-sided faces and boundary sides.

    Parameters
    ----------
    field : CellField
        Cell values whose boundary has been corrected.
    scheme : SnGradScheme
        ``orthogonal``, ``uncorrected``, ``corrected`` or ``limited``.
    coeff : float, optional
        Limiter coefficient used when ``scheme`` is ``limited``.
    """
    return SnGrad(scheme, coeff=coeff).evaluate(field)


def _limit_sn_grad_correction(
    uncorrected: Float[Tensor, " Fs *s"],
    corr: Float[Tensor, " Fs *s"],
    coeff: float,
) -> Float[Tensor, " Fs"]:
    denominator = (1.0 - coeff) * _face_magnitude(corr) + small_like(corr)
    raw = coeff * _face_magnitude(uncorrected) / denominator
    return torch.minimum(torch.ones_like(raw), raw)


def _face_magnitude(values: Float[Tensor, " F *s"]) -> Float[Tensor, " F"]:
    if values.ndim == 1:
        return values.abs()
    flat = values.reshape(values.shape[0], -1)
    return torch.linalg.vector_norm(flat, dim=1)


def _boundary_sn_grad(field: CellField) -> FaceField:
    """``gradientInternal psi_O + gradientBoundary`` on boundary sides."""
    corrected = require_boundary(field)
    grid = field.grid
    psi = field.data
    result = FaceField.zeros(
        grid,
        field.dimension / dimLength,
        field.component_shape,
        name=field.name,
    )
    for kind, side in grid.boundary_keys:
        cells = grid.boundary_cells(kind, side)
        if cells.numel() == 0:
            continue
        result = result.with_boundary_side(
            kind,
            side,
            _linearised_sn_grad(
                psi,
                cells,
                corrected.gradient_internal.boundary_side(kind, side),
                corrected.gradient_boundary.boundary_side(kind, side),
            ),
        )
    return result


def _linearised_sn_grad(
    psi: Float[Tensor, " C *s"],
    cells: Int[Tensor, " Fb"],
    internal: Float[Tensor, " Fb *s"],
    boundary: Float[Tensor, " Fb *s"],
) -> Float[Tensor, " Fb *s"]:
    psi_cells = psi[cells]
    return broadcast_to(internal, psi_cells) * psi_cells + broadcast_to(
        boundary, psi_cells
    )
