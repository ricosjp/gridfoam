"""Solve a unit-viscosity channel driven by pressure or wall motion."""

from __future__ import annotations

import torch
from torch import Tensor
from verifications._common import box_grid

from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.operators.laplacian import laplacian
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import KrylovSolverConfig, PatchName
from gridfoam.meta.enums import (
    DomainBoundaryPatch,
    LaplacianScheme,
    PreconditionerType,
    SolverType,
)
from gridfoam.meta.field_names import FieldName
from gridfoam.utils.dimensions import dimVelocity

_N = 40


def _mesh() -> IGrid:
    """One-cell column across the channel. Streamwise faces are empty."""
    return box_grid(
        (1, _N, 1),
        (0.1, 1.0, 0.1),
        empty=(
            DomainBoundaryPatch.X_MINUS,
            DomainBoundaryPatch.X_PLUS,
            DomainBoundaryPatch.Z_MINUS,
            DomainBoundaryPatch.Z_PLUS,
        ),
    )


def solve_channel(
    *, lid_speed: float, gradient: float
) -> tuple[Tensor, Tensor]:
    """``laplacian(nu, u) = -G`` with a given upper-wall speed."""
    mesh = _mesh()
    zero = torch.zeros((), dtype=mesh.dtype)
    data = torch.zeros(mesh.num_cells, dtype=mesh.dtype)
    patches: dict[PatchName, DirichletBC | EmptyBC] = {
        DomainBoundaryPatch.Y_MINUS: DirichletBC(zero),
        DomainBoundaryPatch.Y_PLUS: DirichletBC(zero.new_tensor(lid_speed)),
        DomainBoundaryPatch.X_MINUS: EmptyBC(),
        DomainBoundaryPatch.X_PLUS: EmptyBC(),
        DomainBoundaryPatch.Z_MINUS: EmptyBC(),
        DomainBoundaryPatch.Z_PLUS: EmptyBC(),
    }
    field = correct_boundary(
        CellField(
            mesh, data, dimension=dimVelocity, name=FieldName("u")
        ).with_boundary_conditions(patches)
    )
    matrix = laplacian(1.0, field, LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL)
    matrix = matrix.add_source(-gradient * mesh.cell_volumes)
    solver = KrylovSolverConfig(
        solver=SolverType.PCG,
        preconditioner=PreconditionerType.DIAGONAL,
        tolerance=1e-12,
        relTol=0.0,
        maxIter=200,
    )
    values, performance = solve(matrix, solver)
    if not performance.converged:
        raise RuntimeError("Channel solve did not converge")
    order = torch.argsort(mesh.cell_centers[:, 1])
    return mesh.cell_centers[order, 1], values[order]
