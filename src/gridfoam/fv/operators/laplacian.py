"""Implicit Gauss Laplacian, OpenFOAM ``fvm::laplacian``.

The matrix has a positive neighbour coefficient and a negative diagonal,
the sign of ``fvm::laplacian``.  ``linear`` or ``harmonic`` interpolates
the scalar diffusivity.  The surface-normal scheme supplies the delta
coefficient.  A corrected scheme puts ``gamma |Sf|`` times the explicit
non-orthogonal gradient into the source and into
``face_flux_correction``.  Boundary diagonals stay in ``internal_coeffs``;
the explicit boundary source is added to ``source``.
"""

from __future__ import annotations

import math
from typing import final, override

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields.boundary import (
    require_boundary,
    require_implicit_boundary,
)
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.interfaces import ILaplacianOperator
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.div import gauss_div
from gridfoam.fv.operators.sn_grad import (
    internal_correction,
    internal_delta,
    sn_grad,
)
from gridfoam.meta.enums import (
    BoundaryKind,
    FaceSide,
    LaplacianScheme,
    SnGradScheme,
)
from gridfoam.utils.broadcast import broadcast_to
from gridfoam.utils.dimensions import dimLength, dimless


def fvc_laplacian(
    psi: CellField,
    scheme: LaplacianScheme = LaplacianScheme.GAUSS_LINEAR_CORRECTED,
    *,
    coeff: float = 0.5,
) -> Float[Tensor, " C *s"]:
    """Explicit cell Laplacian ``div(snGrad(psi) * |Sf|)``.

    The surface-normal scheme is the one named by ``laplacianSchemes``.
    Boundary faces use the field's boundary condition. A corrected
    scheme includes the non-orthogonal term.

    Parameters
    ----------
    psi : CellField
        Cell field whose boundary has been corrected.
    scheme : LaplacianScheme, optional
        ``laplacian(<name>)`` selection. The trailing word is the
        ``snGrad`` scheme.
    coeff : float, optional
        Coefficient of a ``limited`` surface-normal scheme.

    Returns
    -------
    Tensor
        Cell Laplacian, shape ``(num_cells, *component_shape)``.
        Physical units are ``[psi] / length**2``; no metadata is attached.
    """
    return GaussLaplacian(scheme, coeff=coeff).evaluate(psi)


@final
class GaussLaplacian(ILaplacianOperator):
    """Gauss Laplacian with face interpolation and a normal gradient."""

    def __init__(self, scheme: LaplacianScheme, *, coeff: float = 0.5) -> None:
        self.scheme = scheme
        self.coeff = coeff

    @override
    def assemble(self, gamma: CellField, psi: CellField) -> FvMatrix:
        scheme, coeff = self.scheme, self.coeff
        grid = psi.grid
        internal = grid.internal
        normal = scheme.sn_grad
        _validate_diffusivity(gamma)
        gamma_f = _internal_gamma(grid, gamma, scheme.is_harmonic())
        delta = internal_delta(
            grid,
            SnGradScheme.ORTHOGONAL
            if normal is SnGradScheme.ORTHOGONAL
            else SnGradScheme.UNCORRECTED,
        )
        face = delta * gamma_f * internal.mag_Sf_s
        upper = torch.zeros(
            grid.num_internal_faces, dtype=grid.dtype, device=grid.device
        )
        if internal.num_single_faces > 0:
            upper = upper.index_copy(0, internal.single_idx, face)
        diag = torch.zeros(grid.num_cells, dtype=grid.dtype, device=grid.device)
        diag = diag.index_add(0, internal.owner_s, -face)
        diag = diag.index_add(0, internal.neighbour_s, -face)
        source = torch.zeros(
            (grid.num_cells, *psi.component_shape),
            dtype=grid.dtype,
            device=grid.device,
        )
        correction = None
        if normal.is_corrected():
            explicit = internal_correction(psi, normal, coeff=coeff)
            flux = (
                broadcast_to(gamma_f * internal.mag_Sf_s, explicit) * explicit
            )
            source = source.index_add(0, internal.owner_s, -flux)
            source = source.index_add(0, internal.neighbour_s, flux)
            correction = flux
        matrix = FvMatrix(grid, diag, upper, upper.clone(), source, correction)
        return _add_boundary_laplacian(matrix, psi, gamma)

    @override
    def evaluate(self, psi: CellField) -> Tensor:
        scheme, coeff = self.scheme, self.coeff
        normal = sn_grad(psi, scheme.sn_grad, coeff=coeff)
        return gauss_div(psi.grid, normal * FaceField.mag_Sf(psi.grid))


def laplacian(
    gamma: CellField | float,
    psi: CellField,
    scheme: LaplacianScheme = LaplacianScheme.GAUSS_LINEAR_CORRECTED,
    *,
    coeff: float = 0.5,
) -> FvMatrix:
    """Implicit Laplacian of ``psi`` with diffusivity ``gamma``.

    Parameters
    ----------
    gamma : CellField or float
        Finite scalar coefficient; signed coefficients are allowed.
        A field must already have a corrected, finite boundary.
        ``harmonic`` is the OpenFOAM harmonic mean on internal faces;
        boundary faces use the boundary value.
    psi : CellField
        Unknown.  Its boundary linearization supplies the patch
        contribution.
    scheme : LaplacianScheme
        ``Gauss <linear|harmonic> <snGrad>``.
    coeff : float, optional
        Coefficient of a ``limited`` surface-normal scheme, in ``[0, 1]``.
    """
    return GaussLaplacian(scheme, coeff=coeff).assemble(
        uniform_diffusivity(gamma, psi.grid), psi
    )


def uniform_diffusivity(gamma: CellField | float, grid: IGrid) -> CellField:
    """Promote a numeric diffusivity to a uniform calculated field.

    Public operators accept a number for convenience; the assembly works
    on fields only. A field is returned unchanged.

    Parameters
    ----------
    gamma : CellField or float
        Diffusivity. A number becomes a dimensionless field with the
        same value on every cell and boundary face.
    grid : IGrid
        Mesh of the promoted field.

    Returns
    -------
    CellField
        ``gamma`` itself, or the uniform field built from the number.

    Raises
    ------
    ValueError
        The number is not finite.
    """
    if isinstance(gamma, CellField):
        return gamma
    value = float(gamma)
    if not math.isfinite(value):
        raise ValueError("laplacian diffusivity must be finite")
    data = torch.full(
        (grid.num_cells,), value, dtype=grid.dtype, device=grid.device
    )
    faces = FaceField.filled(grid, dimless, value=value)
    return CellField.zeros(grid, dimless).as_calculated(data, faces, dimless)


def boundary_flux(
    field: CellField,
    gamma: CellField | float,
    psi: Float[Tensor, " C *s"] | None = None,
) -> FaceField:
    """Boundary part of ``fvMatrix::flux`` for a Laplacian.

    Each boundary side is ``gamma |Sf| snGrad``, positive out of the
    adjacent cell. ``snGrad`` is the stored linearization applied to
    ``psi`` (the cell values when ``psi`` is omitted). A zero-gradient
    side contributes nothing.

    Parameters
    ----------
    field : CellField
        Unknown whose boundary linearization has been stored.
    gamma : CellField or float
        Scalar diffusivity.  A field must already have a corrected
        boundary.
    psi : Tensor, optional
        Cell values used in the linearization.  The solved field is
        passed here when the coefficients were built before the solve.

    Returns
    -------
    FaceField
        Integrated diffusive flux, dimension ``[gamma] * [field] * length``.
        A plain numeric ``gamma`` is dimensionless in this generic operator.
    """
    corrected = require_implicit_boundary(field)
    values = field.data if psi is None else psi
    grid = field.grid
    gamma = uniform_diffusivity(gamma, grid)
    _validate_diffusivity(gamma)
    dimension = field.dimension * dimLength * gamma.dimension
    flux = FaceField.zeros(grid, dimension, tuple(values.shape[1:]))
    for kind, side in grid.boundary_keys:
        cells = grid.boundary_cells(kind, side)
        if cells.numel() == 0:
            continue
        owner = values[cells]
        internal = corrected.gradient_internal.boundary_side(kind, side)
        explicit = corrected.gradient_boundary.boundary_side(kind, side)
        gradient = broadcast_to(internal, owner) * owner + broadcast_to(
            explicit, owner
        )
        area = torch.linalg.vector_norm(grid.boundary_Sf(kind, side), dim=1)
        scale = _side_gamma(gamma, kind, side) * area
        flux = flux.with_boundary_side(
            kind, side, broadcast_to(scale, gradient) * gradient
        )
    return flux


def _internal_gamma(
    grid: IGrid, gamma: CellField, is_harmonic: bool
) -> Float[Tensor, " Fs"]:
    """Internal-face diffusivity.  ``gamma`` must already be validated."""
    internal = grid.internal
    owner = gamma.data[internal.owner_s]
    neighbour = gamma.data[internal.neighbour_s]
    weight = internal.w_s
    if not is_harmonic:
        return weight * owner + (1.0 - weight) * neighbour
    # Algebraically 1 / reverseLinear(1/gamma). Divide by the larger
    # magnitude first so neither reciprocals nor products of diffusivities
    # overflow in the forward or backward pass.
    owner_is_smaller = owner.abs() <= neighbour.abs()
    smaller = torch.where(owner_is_smaller, owner, neighbour)
    larger = torch.where(owner_is_smaller, neighbour, owner)
    larger_weight = torch.where(owner_is_smaller, weight, 1.0 - weight)
    nonzero = larger != 0
    safe_larger = torch.where(nonzero, larger, torch.ones_like(larger))
    denominator = 1.0 - larger_weight + larger_weight * (smaller / safe_larger)
    # At (0, 0) no unique derivative exists. Use zero for the closed
    # interface; a single zero retains its finite one-sided derivative.
    return torch.where(
        nonzero, smaller / denominator, torch.zeros_like(smaller)
    )


def _add_boundary_laplacian(
    matrix: FvMatrix, psi: CellField, gamma: CellField
) -> FvMatrix:
    corrected = require_implicit_boundary(psi)
    grid = psi.grid
    for kind, side in grid.boundary_keys:
        area = torch.linalg.vector_norm(grid.boundary_Sf(kind, side), dim=1)
        matrix = matrix.with_patch(
            grid.boundary_cells(kind, side),
            _side_gamma(gamma, kind, side) * area,
            corrected.gradient_internal.boundary_side(kind, side),
            corrected.gradient_boundary.boundary_side(kind, side),
        )
    return matrix


def _side_gamma(
    gamma: CellField, kind: BoundaryKind, side: FaceSide
) -> Float[Tensor, " Fb"]:
    """Diffusivity on one boundary side. ``gamma`` is validated."""
    return require_boundary(gamma).psi.boundary_side(kind, side)


def _validate_diffusivity(gamma: CellField) -> None:
    """Accept finite scalar coefficients, including signed Laplacians."""
    if gamma.component_shape != ():
        raise ValueError(
            "laplacian diffusivity must be a scalar, "
            + f"got component shape {gamma.component_shape}"
        )
    values = (gamma.data, *require_boundary(gamma).psi.boundary_sides())
    if any(not torch.isfinite(side).all() for side in values):
        raise ValueError("laplacian diffusivity must be finite")
