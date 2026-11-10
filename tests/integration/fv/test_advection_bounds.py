"""Upwind implicit advection keeps a scalar pulse inside its initial bounds.

The previous campaign marched every limited scheme across a refined
mesh for several dozen steps. What remains is one implicit Euler plus
``Gauss upwind`` step sequence on 16 cells: the pulse stays in
``[0, 1]`` and its centroid moves downstream.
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
from gridfoam.core.fields.face import FaceField
from gridfoam.fv import ddt, implicit_div
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import KrylovSolverConfig
from gridfoam.meta.enums import (
    DdtScheme,
    DivScheme,
    DomainBoundaryPatch,
    PreconditionerType,
    SolverType,
)
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless, dimVolumetricFlux

_N = 16
_STEPS = 8


def test_upwind_pulse_stays_bounded_and_moves_downstream() -> None:
    """Eight implicit upwind steps at CFL 0.1 keep the pulse in ``[0, 1]``."""
    grid = make_grid(
        (_N, 1, 1),
        upper=(1.0, 0.1, 0.1),
        empty=(
            DomainBoundaryPatch.Y_MINUS,
            DomainBoundaryPatch.Y_PLUS,
            DomainBoundaryPatch.Z_MINUS,
            DomainBoundaryPatch.Z_PLUS,
        ),
    )
    x_coord = grid.cell_centers[:, 0]
    pulse = ((x_coord >= 0.25) & (x_coord < 0.45)).to(dtype=grid.dtype)
    field = correct_boundary(
        CellField(
            grid, pulse, dimless, name=field_name("q")
        ).with_boundary_conditions(
            {
                DomainBoundaryPatch.X_MINUS: DirichletBC(
                    torch.zeros((), dtype=grid.dtype)
                ),
                DomainBoundaryPatch.X_PLUS: ZeroGradientBC(),
                DomainBoundaryPatch.Y_MINUS: EmptyBC(),
                DomainBoundaryPatch.Y_PLUS: EmptyBC(),
                DomainBoundaryPatch.Z_MINUS: EmptyBC(),
                DomainBoundaryPatch.Z_PLUS: EmptyBC(),
            }
        )
    )
    dt = 0.1 / _N
    field = field.store_old_time(dt)
    phi = FaceField.zeros(grid, dimVolumetricFlux).with_single(
        grid.internal.Sf_s[:, 0]
    )
    for kind, side in grid.boundary_keys:
        phi = phi.with_boundary_side(
            kind, side, grid.boundary_Sf(kind, side)[:, 0]
        )
    volume = grid.cell_volumes
    initial_centroid = float(
        (pulse * x_coord * volume).sum() / (pulse * volume).sum()
    )
    solver = KrylovSolverConfig(
        solver=SolverType.PBICG_STAB,
        preconditioner=PreconditionerType.DIAGONAL,
        tolerance=1e-12,
        relTol=0.0,
        maxIter=200,
    )
    values = pulse
    for _ in range(_STEPS):
        matrix = ddt(field, dt, DdtScheme.EULER) + implicit_div(
            phi, field, DivScheme.GAUSS_UPWIND
        )
        values, performance = solve(matrix, solver, psi=field.data)
        assert performance.converged
        field = correct_boundary(field.with_data(values)).store_old_time(dt)
    assert float(values.min()) >= -1e-10
    assert float(values.max()) <= 1.0 + 1e-10
    centroid = float(
        (values * x_coord * volume).sum() / (values * volume).sum()
    )
    assert centroid > initial_centroid + 0.02
