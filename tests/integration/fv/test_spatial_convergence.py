"""Manufactured Poisson problem on two Cartesian resolutions.

``laplacian(psi) = -2 pi^2 sin(pi x) sin(pi y)`` with ``psi = 0`` on the
square boundary and empty spanwise patches, as in
``validations/analytical/poisson/run.py``. The maximum error on 16 cells
is below half the error on 8 cells.
"""

from __future__ import annotations

import math

import torch
from tests.helpers import make_grid

from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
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


def _poisson_error(n: int) -> float:
    """Maximum ``|psi - sin(pi x) sin(pi y)|`` on an ``n`` by ``n`` mesh.

    Parameters
    ----------
    n : int
        Cells along x and y. The spanwise direction is one empty cell.

    Returns
    -------
    float
        Maximum absolute error at cell centres.
    """
    mesh = make_grid((n, n, 1))
    zero = torch.zeros((), dtype=mesh.dtype)
    field = correct_boundary(
        CellField.zeros(
            mesh, dimless, name=field_name("psi")
        ).with_boundary_conditions(
            {
                DomainBoundaryPatch.X_MINUS: DirichletBC(zero),
                DomainBoundaryPatch.X_PLUS: DirichletBC(zero),
                DomainBoundaryPatch.Y_MINUS: DirichletBC(zero),
                DomainBoundaryPatch.Y_PLUS: DirichletBC(zero),
                DomainBoundaryPatch.Z_MINUS: EmptyBC(),
                DomainBoundaryPatch.Z_PLUS: EmptyBC(),
            }
        )
    )
    centres = mesh.cell_centers
    sine = torch.sin(math.pi * centres[:, 0]) * torch.sin(
        math.pi * centres[:, 1]
    )
    matrix = laplacian(1.0, field, LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL)
    matrix = matrix.add_source(-2.0 * math.pi**2 * sine * mesh.cell_volumes)
    values, performance = solve(
        matrix,
        KrylovSolverConfig(
            solver=SolverType.PCG,
            preconditioner=PreconditionerType.DIAGONAL,
            tolerance=1e-12,
            relTol=0.0,
            maxIter=500,
        ),
    )
    assert performance.converged
    return float((values - sine).abs().max())


def test_poisson_error_drops_from_8_to_16_cells() -> None:
    """Refining the Cartesian mesh from 8 to 16 cells reduces the error."""
    coarse = _poisson_error(8)
    fine = _poisson_error(16)
    assert fine < 0.5 * coarse
