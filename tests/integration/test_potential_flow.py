"""Potential-flow initialisation does not increase the flux divergence."""

from __future__ import annotations

import torch
from tests.helpers import make_grid

from gridfoam.algorithm.potential import potential_flow
from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    SlipBC,
    ZeroGradientBC,
)
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.operators.div import gauss_div
from gridfoam.fv.operators.flux import flux
from gridfoam.meta.config import (
    FvSchemesConfig,
    KrylovSolverConfig,
    PotentialFlowConfig,
)
from gridfoam.meta.enums import (
    DomainBoundaryPatch,
    PreconditionerType,
    SolverType,
)
from gridfoam.meta.field_names import VELOCITY
from gridfoam.utils.dimensions import dimVelocity


def test_potential_flow_does_not_increase_divergence() -> None:
    """The initialised flux is no more divergent than ``flux(U)``.

    The internal velocity grows in ``x``, so the input flux is divergent.
    ``potential_flow`` replaces it with a potential field.
    """
    grid = make_grid((6, 4, 1))
    velocity = CellField.uniform(
        grid,
        [0.0, 0.0, 0.0],
        dimVelocity,
        name=VELOCITY,
        boundary_conditions={
            DomainBoundaryPatch.X_MINUS: DirichletBC(
                torch.tensor([1.0, 0.0, 0.0], dtype=grid.dtype)
            ),
            DomainBoundaryPatch.X_PLUS: ZeroGradientBC(),
            DomainBoundaryPatch.Y_MINUS: SlipBC(),
            DomainBoundaryPatch.Y_PLUS: SlipBC(),
            DomainBoundaryPatch.Z_MINUS: EmptyBC(),
            DomainBoundaryPatch.Z_PLUS: EmptyBC(),
        },
    )
    data = torch.zeros_like(velocity.data)
    data[:, 0] = grid.cell_centers[:, 0]
    velocity = correct_boundary(velocity.with_data(data))
    incoming = gauss_div(grid, flux(velocity))

    scheme = FvDiscretization(
        FvSchemesConfig.model_validate(
            {
                "gradSchemes": {"default": "Gauss linear"},
                "divSchemes": {"default": "Gauss linear"},
                "laplacianSchemes": {"default": "Gauss linear orthogonal"},
                "interpolationSchemes": {"default": "linear"},
                "snGradSchemes": {"default": "orthogonal"},
            }
        )
    )
    solved = potential_flow(
        velocity,
        scheme,
        KrylovSolverConfig(
            solver=SolverType.PCG,
            preconditioner=PreconditionerType.DIAGONAL,
            tolerance=1.0e-10,
            rel_tol=0.0,
            max_iter=40,
        ),
        PotentialFlowConfig(),
    )
    outgoing = gauss_div(grid, solved.phi)
    initial_norm = torch.linalg.vector_norm(incoming)
    final_norm = torch.linalg.vector_norm(outgoing)
    assert float(final_norm) <= float(initial_norm) + 1.0e-6
    assert float(initial_norm) > 0.0
