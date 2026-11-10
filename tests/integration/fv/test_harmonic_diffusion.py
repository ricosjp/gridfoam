"""Harmonic and linear diffusivity interpolation inside ``laplacian``.

On a uniform mesh the owner weight is one half, so the harmonic scheme
stores the harmonic mean and the linear scheme stores the arithmetic
mean. A zero cell blocks the faces it touches. The harmonic mean then
solves steady series conduction; linear interpolation does not.
"""

from __future__ import annotations

import torch
from tests.helpers import make_grid

from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid.interface import IGrid
from gridfoam.fv import laplacian
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import KrylovSolverConfig
from gridfoam.meta.enums import (
    DomainBoundaryPatch,
    LaplacianScheme,
    PreconditionerType,
    SolverType,
)
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless

_EMPTY = (
    DomainBoundaryPatch.Y_MINUS,
    DomainBoundaryPatch.Y_PLUS,
    DomainBoundaryPatch.Z_MINUS,
    DomainBoundaryPatch.Z_PLUS,
)


def _channel(n: int = 8) -> IGrid:
    """Unit interval with empty spanwise patches.

    Parameters
    ----------
    n : int, optional
        Cells along x.

    Returns
    -------
    IGrid
        One-dimensional Cartesian grid.
    """
    return make_grid((n, 1, 1), empty=_EMPTY)


def _diffusivity(grid: IGrid, data: torch.Tensor) -> CellField:
    """Scalar diffusivity with zero-gradient or empty boundaries.

    Parameters
    ----------
    grid : IGrid
        Grid that owns ``data``.
    data : torch.Tensor
        Cell values, shape ``[C]``.

    Returns
    -------
    CellField
        Corrected scalar field.
    """
    patches = {}
    for name, blocks in grid.patches.items():
        if blocks and all(block.Sf.abs().sum() == 0 for block in blocks):
            patches[name] = EmptyBC()
        else:
            patches[name] = ZeroGradientBC()
    return correct_boundary(
        CellField(
            grid, data, dimless, name=field_name("gamma")
        ).with_boundary_conditions(patches)
    )


def _face_coefficient(
    grid: IGrid, gamma: CellField, harmonic: bool
) -> torch.Tensor:
    """Internal-face coefficient of ``laplacian(gamma, psi)``.

    Parameters
    ----------
    grid : IGrid
        Mesh used to build ``gamma``.
    gamma : CellField
        Corrected diffusivity.
    harmonic : bool
        ``True`` selects ``Gauss harmonic orthogonal``.

    Returns
    -------
    torch.Tensor
        ``upper`` on single-sided faces, shape ``[Fs]``.
    """
    scheme = (
        LaplacianScheme.GAUSS_HARMONIC_ORTHOGONAL
        if harmonic
        else LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL
    )
    psi = _diffusivity(grid, torch.zeros(grid.num_cells, dtype=grid.dtype))
    matrix = laplacian(gamma, psi, scheme)
    return matrix.upper[grid.internal.single_idx]


def test_face_value_is_the_mean_across_a_jump() -> None:
    """Harmonic faces use the harmonic mean, linear the arithmetic mean."""
    grid = _channel()
    x_coord = grid.cell_centers[:, 0]
    data = torch.where(
        x_coord < 0.5, torch.ones_like(x_coord), torch.full_like(x_coord, 100.0)
    )
    gamma = _diffusivity(grid, data)
    internal = grid.internal
    owner = gamma.data[internal.owner_s]
    neighbour = gamma.data[internal.neighbour_s]
    weight = internal.w_s
    torch.testing.assert_close(weight, torch.full_like(weight, 0.5))
    harmonic = 2.0 * owner * neighbour / (owner + neighbour)
    arithmetic = weight * owner + (1.0 - weight) * neighbour
    separation = (
        grid.cell_centers[internal.neighbour_s]
        - grid.cell_centers[internal.owner_s]
    )
    delta = 1.0 / torch.linalg.vector_norm(separation, dim=1)
    scale = delta * internal.mag_Sf_s
    x_face = grid.cell_centers[:, 0]
    interface = (x_face[internal.owner_s] < 0.5) != (
        x_face[internal.neighbour_s] < 0.5
    )

    harmonic_face = _face_coefficient(grid, gamma, harmonic=True)
    linear_face = _face_coefficient(grid, gamma, harmonic=False)

    torch.testing.assert_close(
        harmonic_face, scale * harmonic, atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(
        linear_face, scale * arithmetic, atol=1e-12, rtol=1e-12
    )
    assert bool(interface.any())
    assert (
        float((harmonic[interface] - arithmetic[interface]).abs().min()) > 1.0
    )


def test_zero_diffusivity_blocks_the_touching_faces() -> None:
    """A zero cell forces a zero harmonic face value on its faces."""
    grid = _channel()
    x_coord = grid.cell_centers[:, 0]
    data = torch.where(
        x_coord < 0.5, torch.zeros_like(x_coord), torch.full_like(x_coord, 2.0)
    )
    gamma = _diffusivity(grid, data)
    internal = grid.internal
    owner = gamma.data[internal.owner_s]
    neighbour = gamma.data[internal.neighbour_s]
    face = _face_coefficient(grid, gamma, harmonic=True)
    separation = (
        grid.cell_centers[internal.neighbour_s]
        - grid.cell_centers[internal.owner_s]
    )
    delta = 1.0 / torch.linalg.vector_norm(separation, dim=1)
    gamma_f = face / (delta * internal.mag_Sf_s)
    blocked = (owner == 0) | (neighbour == 0)
    assert bool(blocked.any())
    torch.testing.assert_close(
        gamma_f[blocked], torch.zeros_like(gamma_f[blocked])
    )


def test_harmonic_series_conduction_matches_the_exact_profile() -> None:
    """Harmonic interpolation recovers piecewise-linear series conduction.

    ``gamma = 1`` on ``x < 0.5`` and ``gamma = 100`` beyond it, with
    ``T(0) = 0`` and ``T(1) = 1``. Linear interpolation leaves an
    ``O(10^-1)`` profile error on eight cells.
    """
    grid = _channel()
    x_coord = grid.cell_centers[:, 0]
    contrast = 100.0
    gamma = _diffusivity(
        grid,
        torch.where(
            x_coord < 0.5,
            torch.ones_like(x_coord),
            torch.full_like(x_coord, contrast),
        ),
    )
    zero = torch.zeros((), dtype=grid.dtype)
    one = torch.ones((), dtype=grid.dtype)
    temperature = correct_boundary(
        CellField.zeros(
            grid, dimless, name=field_name("T")
        ).with_boundary_conditions(
            {
                DomainBoundaryPatch.X_MINUS: DirichletBC(zero),
                DomainBoundaryPatch.X_PLUS: DirichletBC(one),
                DomainBoundaryPatch.Y_MINUS: EmptyBC(),
                DomainBoundaryPatch.Y_PLUS: EmptyBC(),
                DomainBoundaryPatch.Z_MINUS: EmptyBC(),
                DomainBoundaryPatch.Z_PLUS: EmptyBC(),
            }
        )
    )
    flux_density = 1.0 / (0.5 + 0.5 / contrast)
    exact = flux_density * torch.where(
        x_coord < 0.5, x_coord, 0.5 + (x_coord - 0.5) / contrast
    )
    solver = KrylovSolverConfig(
        solver=SolverType.PCG,
        preconditioner=PreconditionerType.DIC,
        tolerance=1e-12,
        relTol=0.0,
        maxIter=500,
    )
    errors = {}
    for scheme in (
        LaplacianScheme.GAUSS_HARMONIC_ORTHOGONAL,
        LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL,
    ):
        values, performance = solve(
            laplacian(gamma, temperature, scheme), solver
        )
        assert performance.converged
        errors[scheme] = float((values - exact).abs().max())
    assert errors[LaplacianScheme.GAUSS_HARMONIC_ORTHOGONAL] < 1e-8
    assert errors[LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL] > 1e-2
