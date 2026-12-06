"""Gauss divergence, OpenFOAM ``fvc::div`` and ``fvm::div``.

The explicit form interpolates with the ``div`` scheme and integrates
``psi_f`` with ``Sf``.  Passing ``phi`` selects ``surfaceIntegrate(phi psi_f)``.
The implicit form builds the convection matrix of ``fvm::div(phi, psi)``:
owner weight ``w`` gives ``lower = -w phi`` and ``upper = (1 - w) phi``,
then ``negSumDiag``.  A corrected scheme puts ``phi`` times the explicit
face correction into the source and into ``face_flux_correction``.
"""

from __future__ import annotations

from typing import final, override

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields.boundary import require_implicit_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.interfaces import IDivOperator
from gridfoam.fv.interpolate.surface import (
    face_correction,
    owner_weight,
    surface_interpolate,
)
from gridfoam.fv.matrix import FvMatrix
from gridfoam.meta.enums import DivScheme, GradScheme
from gridfoam.utils.broadcast import broadcast_to


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def gauss_div(grid: IGrid, flux: FaceField) -> Float[Tensor, " C *s"]:
    """Integrate a face flux, ``sum_f flux / V``.

    ``flux.single`` is positive along the internal area vectors: the
    owner gains it and the neighbour loses it. Each boundary side is
    the outward flux of its adjacent cell.

    Parameters
    ----------
    grid : IGrid
        Grid that owns ``flux``.
    flux : FaceField
        Face flux of the transported quantity.

    Returns
    -------
    Tensor
        Cell divergence, shape ``(num_cells, *component_shape)``.
        Physical units are ``[flux] / volume``; no metadata is attached.
    """
    internal = grid.internal
    acc = torch.zeros(
        (grid.num_cells, *flux.component_shape),
        dtype=flux.single.dtype,
        device=flux.single.device,
    )
    acc = acc.index_add(0, internal.owner_s, flux.single)
    acc = acc.index_add(0, internal.neighbour_s, -flux.single)
    for kind, side in grid.boundary_keys:
        acc = acc.index_add(
            0,
            grid.boundary_cells(kind, side),
            flux.boundary_side(kind, side),
        )
    return acc / broadcast_to(grid.cell_volumes, acc)


def div(
    field: CellField,
    scheme: DivScheme = DivScheme.GAUSS_LINEAR,
    *,
    phi: FaceField | None = None,
    coeff: float = 1.0,
    grad_scheme: GradScheme = GradScheme.GAUSS_LINEAR,
    grad_coeff: float = 1.0,
    grad_base: GradScheme = GradScheme.GAUSS_LINEAR,
) -> Float[Tensor, " C *s"]:
    """Explicit divergence of a field, optionally with a convection flux.

    Without ``phi`` the last axis of ``field`` is contracted with the area
    vectors.  A vector field yields a scalar.  With ``phi`` the interpolated
    field is multiplied by that flux and integrated.  Upwind, LUST and the
    limiters require ``phi``.  Boundary values come from ``field.boundary``.

    Parameters
    ----------
    field : CellField
        Volume field whose boundary has been corrected.
    scheme : DivScheme
        Gauss scheme used to interpolate ``field``.
    phi : FaceField, optional
        Scalar face flux of the convective form.
    coeff : float, optional
        ``limitedLinear`` coefficient in ``[0, 1]``.
    grad_scheme : GradScheme, optional
        Gradient used by ``linearUpwind`` and ``LUST``. ``cubic`` always
        uses ``Gauss linear``.
    grad_coeff : float, optional
        Coefficient in ``[0, 1]`` when ``grad_scheme`` is ``cellLimited``.
    grad_base : GradScheme, optional
        Unlimited base gradient when ``grad_scheme`` is ``cellLimited``.

    Returns
    -------
    Tensor
        Cell divergence, with units ``[field] / length`` without ``phi``,
        or ``[phi] * [field] / volume`` with it. No metadata is attached.
    """
    return GaussDiv(
        scheme,
        coeff=coeff,
        grad_scheme=grad_scheme,
        grad_coeff=grad_coeff,
        grad_base=grad_base,
    ).evaluate(field, phi)


@final
class GaussDiv(IDivOperator):
    """Implicit and explicit div share one selected face scheme."""

    def __init__(
        self,
        scheme: DivScheme,
        *,
        coeff: float = 1.0,
        grad_scheme: GradScheme = GradScheme.GAUSS_LINEAR,
        grad_coeff: float = 1.0,
        grad_base: GradScheme = GradScheme.GAUSS_LINEAR,
    ) -> None:
        self.scheme = scheme
        self.coeff = coeff
        self.grad_scheme = grad_scheme
        self.grad_coeff = grad_coeff
        self.grad_base = grad_base

    @override
    def assemble(self, phi: FaceField, field: CellField) -> FvMatrix:
        scheme, coeff = self.scheme, self.coeff
        grad_scheme, grad_coeff, grad_base = (
            self.grad_scheme,
            self.grad_coeff,
            self.grad_base,
        )
        if phi.component_shape != ():
            raise ValueError("the convection flux phi must be a scalar")
        grid = field.grid
        internal = grid.internal
        flux = phi.single
        weight = owner_weight(field, flux, scheme, coeff=coeff)
        lower_s = -weight * flux
        upper_s = flux + lower_s
        upper = torch.zeros(
            grid.num_internal_faces, dtype=grid.dtype, device=grid.device
        )
        lower = torch.zeros_like(upper)
        if internal.num_single_faces > 0:
            upper = upper.index_copy(0, internal.single_idx, upper_s)
            lower = lower.index_copy(0, internal.single_idx, lower_s)
        diag = torch.zeros(grid.num_cells, dtype=grid.dtype, device=grid.device)
        diag = diag.index_add(0, internal.owner_s, -lower_s)
        diag = diag.index_add(0, internal.neighbour_s, -upper_s)
        source = torch.zeros(
            (grid.num_cells, *field.component_shape),
            dtype=grid.dtype,
            device=grid.device,
        )
        correction = _explicit_flux(
            field,
            phi,
            flux,
            scheme,
            coeff,
            grad_scheme,
            grad_coeff,
            grad_base,
        )
        if correction is not None:
            source = source.index_add(0, internal.owner_s, -correction)
            source = source.index_add(0, internal.neighbour_s, correction)
        matrix = FvMatrix(grid, diag, upper, lower, source, correction)
        return _convection_boundary(matrix, field, phi)

    @override
    def evaluate(
        self, field: CellField, phi: FaceField | None = None
    ) -> Tensor:
        scheme, coeff = self.scheme, self.coeff
        grad_scheme, grad_coeff, grad_base = (
            self.grad_scheme,
            self.grad_coeff,
            self.grad_base,
        )
        psi_f = surface_interpolate(
            field,
            scheme,
            phi=phi,
            coeff=coeff,
            grad_scheme=grad_scheme,
            grad_coeff=grad_coeff,
            grad_base=grad_base,
        )
        if phi is None:
            if not field.component_shape or field.component_shape[-1] != 3:
                raise ValueError(
                    "divergence contracts the last axis with Sf, "
                    + f"got component shape {field.component_shape}"
                )
            if psi_f.grid is not field.grid:
                raise ValueError("face values belong to a different grid")
            return gauss_div(field.grid, psi_f.dot_Sf())
        if phi.component_shape != ():
            raise ValueError("the convection flux phi must be a scalar")
        return gauss_div(field.grid, psi_f * phi)


@final
class BoundedDiv(IDivOperator):
    """OpenFOAM ``bounded``: subtract ``div(phi) psi`` from a convection.

    ``boundedConvectionScheme`` removes the continuity error of ``phi``
    from the convected term, implicitly as ``fvm::Sp(div(phi), psi)``
    and explicitly as ``div(phi) psi``. Without a flux the inner
    divergence is returned unchanged.

    Parameters
    ----------
    inner : IDivOperator
        The convection scheme being bounded.
    """

    def __init__(self, inner: IDivOperator) -> None:
        self.inner = inner

    @override
    def assemble(self, phi: FaceField, field: CellField) -> FvMatrix:
        matrix = self.inner.assemble(phi, field)
        return matrix.sp(-gauss_div(field.grid, phi))

    @override
    def evaluate(
        self, field: CellField, phi: FaceField | None = None
    ) -> Tensor:
        convective = self.inner.evaluate(field, phi)
        if phi is None:
            return convective
        divergence = gauss_div(field.grid, phi)
        return convective - broadcast_to(divergence, convective) * field.data


def implicit_div(
    phi: FaceField,
    field: CellField,
    scheme: DivScheme = DivScheme.GAUSS_UPWIND,
    *,
    coeff: float = 1.0,
    grad_scheme: GradScheme = GradScheme.GAUSS_LINEAR,
    grad_coeff: float = 1.0,
    grad_base: GradScheme = GradScheme.GAUSS_LINEAR,
) -> FvMatrix:
    """Implicit convection matrix from the Gauss face scheme.

    Parameters
    ----------
    phi : FaceField
        Scalar face flux, positive along ``Sf``.
    field : CellField
        Convected field whose boundary has been corrected.
    scheme : DivScheme
        Gauss scheme.  Its owner weight is implicit.  ``linearUpwind``,
        ``LUST``, ``cubic`` and a hanging ``linear`` correction are explicit.
    coeff : float, optional
        ``limitedLinear`` coefficient in ``[0, 1]``.
    grad_scheme : GradScheme, optional
        Gradient used by ``linearUpwind`` and ``LUST``. ``cubic`` always
        uses ``Gauss linear``.
    grad_coeff : float, optional
        Coefficient in ``[0, 1]`` when ``grad_scheme`` is ``cellLimited``.
    grad_base : GradScheme, optional
        Unlimited base gradient when ``grad_scheme`` is ``cellLimited``.
    """
    return GaussDiv(
        scheme,
        coeff=coeff,
        grad_scheme=grad_scheme,
        grad_coeff=grad_coeff,
        grad_base=grad_base,
    ).assemble(phi, field)


def _explicit_flux(
    field: CellField,
    phi: FaceField,
    flux: Float[Tensor, " Fs"],
    scheme: DivScheme,
    coeff: float,
    grad_scheme: GradScheme,
    grad_coeff: float,
    grad_base: GradScheme,
) -> Float[Tensor, " Fs *s"] | None:
    """``phi`` times the face correction left out of the owner weight."""
    correction = face_correction(
        field,
        scheme,
        phi=phi,
        coeff=coeff,
        grad_scheme=grad_scheme,
        grad_coeff=grad_coeff,
        grad_base=grad_base,
    )
    if correction is None:
        return None
    return broadcast_to(flux, correction) * correction


def _convection_boundary(
    matrix: FvMatrix, field: CellField, phi: FaceField
) -> FvMatrix:
    """``patchFlux * valueInternalCoeffs`` and the explicit boundary source."""
    corrected = require_implicit_boundary(field)
    grid = field.grid
    for kind, side in grid.boundary_keys:
        matrix = matrix.with_patch(
            grid.boundary_cells(kind, side),
            phi.boundary_side(kind, side),
            corrected.value_internal.boundary_side(kind, side),
            corrected.value_boundary.boundary_side(kind, side),
        )
    return matrix
