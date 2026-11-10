"""Limited convection remains differentiable on a smooth scalar field.

The former standalone TVD module is gone. ``implicit_div`` with a
limited Gauss scheme builds the owner weight from the limiter, and that
weight is differentiable for ``vanLeer`` and ``limitedLinear`` on a
sine wave. A constant field advected by a solenoidal flux has zero
divergence for the same schemes.
"""

from __future__ import annotations

import math

import pytest
import torch
from tests.helpers import make_grid

from gridfoam.boundary.conditions.basic import EmptyBC, ZeroGradientBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.interface import IGrid
from gridfoam.fv import implicit_div
from gridfoam.meta.enums import DivScheme, DomainBoundaryPatch
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless, dimVolumetricFlux

_EMPTY = (
    DomainBoundaryPatch.Y_MINUS,
    DomainBoundaryPatch.Y_PLUS,
    DomainBoundaryPatch.Z_MINUS,
    DomainBoundaryPatch.Z_PLUS,
)


def _channel() -> IGrid:
    """Eight-cell channel with empty spanwise faces.

    Returns
    -------
    IGrid
        Cartesian grid of resolution ``(8, 1, 1)``.
    """
    return make_grid((8, 1, 1), empty=_EMPTY)


def _boundaries(grid: IGrid) -> dict:
    """Zero-gradient on real patches and empty on zero-area patches.

    Parameters
    ----------
    grid : IGrid
        Grid whose patch names are the dictionary keys.

    Returns
    -------
    dict
        One condition per patch.
    """
    patches = {}
    for name, blocks in grid.patches.items():
        if blocks and all(block.Sf.abs().sum() == 0 for block in blocks):
            patches[name] = EmptyBC()
        else:
            patches[name] = ZeroGradientBC()
    return patches


def _unit_flux(grid: IGrid) -> FaceField:
    """Flux of ``U = (1, 0, 0)``, which ``gauss_div`` maps to zero.

    Parameters
    ----------
    grid : IGrid
        Grid that owns the faces.

    Returns
    -------
    FaceField
        Scalar face flux.
    """
    phi = FaceField.zeros(grid, dimVolumetricFlux).with_single(
        grid.internal.Sf_s[:, 0]
    )
    for kind, side in grid.boundary_keys:
        phi = phi.with_boundary_side(
            kind, side, grid.boundary_Sf(kind, side)[:, 0]
        )
    return phi


@pytest.mark.parametrize(
    "scheme",
    [DivScheme.GAUSS_VAN_LEER, DivScheme.GAUSS_LIMITED_LINEAR],
)
def test_limited_div_is_differentiable_on_a_smooth_field(
    scheme: DivScheme,
) -> None:
    """``torch.autograd.grad`` of a limited implicit divergence is finite."""
    grid = _channel()
    data = (
        torch.sin(math.pi * grid.cell_centers[:, 0]).detach().requires_grad_()
    )
    field = correct_boundary(
        CellField(
            grid, data, dimless, name=field_name("psi")
        ).with_boundary_conditions(_boundaries(grid))
    )
    matrix = implicit_div(_unit_flux(grid), field, scheme)
    weights = torch.linspace(
        0.5, 1.5, data.numel(), dtype=grid.dtype, device=grid.device
    )
    loss = (matrix.multiply(field.data) * weights).sum()

    (gradient,) = torch.autograd.grad(loss, data)

    assert torch.isfinite(gradient).all()
    assert float(gradient.abs().sum()) > 0.0


@pytest.mark.parametrize(
    "scheme",
    [
        DivScheme.GAUSS_VAN_LEER,
        DivScheme.GAUSS_LIMITED_LINEAR,
        DivScheme.GAUSS_UPWIND,
    ],
)
def test_constant_field_has_zero_limited_divergence(scheme: DivScheme) -> None:
    """A constant advected by ``U = (1, 0, 0)`` has zero cell divergence."""
    grid = _channel()
    field = correct_boundary(
        CellField.uniform(
            grid, 3.0, dimless, name=field_name("psi")
        ).with_boundary_conditions(_boundaries(grid))
    )
    matrix = implicit_div(_unit_flux(grid), field, scheme)
    action = matrix.multiply(field.data) - matrix.source
    torch.testing.assert_close(
        action, torch.zeros_like(action), atol=1e-12, rtol=1e-12
    )
