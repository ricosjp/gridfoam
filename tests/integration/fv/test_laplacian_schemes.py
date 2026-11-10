"""Laplacian flux matches ``gamma_f |Sf| snGrad`` on internal faces.

``orthogonal`` stores no explicit correction. ``corrected`` does, and on
a once-refined mesh that correction changes the flux of a nonlinear
field. Both still agree with ``sn_grad`` of the same surface-normal
scheme.
"""

from __future__ import annotations

import torch
from tests.helpers import make_grid, refined_grid

from gridfoam.boundary.conditions.basic import EmptyBC, ZeroGradientBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid.interface import IGrid
from gridfoam.fv import laplacian, sn_grad
from gridfoam.meta.enums import LaplacianScheme, SnGradScheme
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless


def _corrected_scalar(grid: IGrid, data: torch.Tensor, name: str) -> CellField:
    """Scalar field with zero-gradient or empty boundaries.

    Parameters
    ----------
    grid : IGrid
        Grid that owns the cells.
    data : torch.Tensor
        Cell values, shape ``[C]``.
    name : str
        Field label.

    Returns
    -------
    CellField
        Corrected scalar field.
    """
    patches = {}
    for patch_name, blocks in grid.patches.items():
        if blocks and all(block.Sf.abs().sum() == 0 for block in blocks):
            patches[patch_name] = EmptyBC()
        else:
            patches[patch_name] = ZeroGradientBC()
    return correct_boundary(
        CellField(
            grid, data, dimless, name=field_name(name)
        ).with_boundary_conditions(patches)
    )


def _gamma_f(grid: IGrid, gamma: CellField) -> torch.Tensor:
    """Linear internal-face diffusivity.

    Parameters
    ----------
    grid : IGrid
        Grid supplying owner weights.
    gamma : CellField
        Cell diffusivity.

    Returns
    -------
    torch.Tensor
        Interpolated diffusivity, shape ``[Fs]``.
    """
    internal = grid.internal
    weight = internal.w_s
    return (
        weight * gamma.data[internal.owner_s]
        + (1.0 - weight) * gamma.data[internal.neighbour_s]
    )


def test_laplacian_flux_matches_sn_grad() -> None:
    """Matrix flux equals ``gamma_f |Sf| snGrad`` for both normal schemes."""
    grid = refined_grid()
    x_coord = grid.cell_centers[:, 0]
    y_coord = grid.cell_centers[:, 1]
    psi = _corrected_scalar(grid, x_coord.square() + y_coord, "psi")
    gamma = _corrected_scalar(grid, 1.0 + x_coord, "gamma")
    pairs = (
        (
            LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL,
            SnGradScheme.ORTHOGONAL,
            False,
        ),
        (LaplacianScheme.GAUSS_LINEAR_CORRECTED, SnGradScheme.CORRECTED, True),
    )
    fluxes = []
    gamma_face = _gamma_f(grid, gamma)
    area = grid.internal.mag_Sf_s
    for laplacian_scheme, normal_scheme, expects_correction in pairs:
        matrix = laplacian(gamma, psi, laplacian_scheme)
        if expects_correction:
            assert matrix.face_flux_correction is not None
        else:
            assert matrix.face_flux_correction is None
        flux = matrix.flux(psi.data)
        expected = gamma_face * area * sn_grad(psi, normal_scheme).single
        torch.testing.assert_close(flux, expected, atol=1e-12, rtol=1e-12)
        fluxes.append(flux)
    hanging = grid.internal.hang_idx
    assert hanging.numel() > 0
    assert float((fluxes[0][hanging] - fluxes[1][hanging]).abs().max()) > 1e-8


def test_orthogonal_laplacian_of_a_linear_field_has_the_exact_flux() -> None:
    """On a uniform mesh, ``flux(x)`` is ``n_x |Sf|``."""
    grid = make_grid((4, 4, 1))
    psi = _corrected_scalar(grid, grid.cell_centers[:, 0], "psi")
    matrix = laplacian(1.0, psi, LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL)
    area = grid.internal.Sf_s
    normal_flux = area[:, 0]
    torch.testing.assert_close(
        matrix.flux(psi.data), normal_flux, atol=1e-12, rtol=1e-12
    )
    assert matrix.face_flux_correction is None
