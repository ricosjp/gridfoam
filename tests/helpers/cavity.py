"""Lid-driven cavity for the adjoint tests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from gridfoam.adjoint import (
    FlowState,
    SimpleInputs,
    SimpleProblem,
    TensorState,
)
from gridfoam.algorithm import Simple
from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.equation.context import SolverContext
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.operators.flux import flux
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import (
    FvSchemesConfig,
    FvSolutionConfig,
    SIMPLEAlgorithm,
)
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.field_names import FieldName
from gridfoam.utils.dimensions import (
    dimKinematicPressure,
    dimVelocity,
    dimViscosity,
)
from tests.helpers.grids import make_grid


@dataclass
class Cavity:
    """Fixed 4 x 4 cavity whose parameters are ``(nu, lid_speed)``."""

    grid: AxisProjectedGrid
    schemes: FvDiscretization
    solution: SolverProvider
    config: SIMPLEAlgorithm

    def flow_state(self, lid_speed: float | torch.Tensor = 1.0) -> FlowState:
        """Quiescent velocity and pressure with a moving lid."""
        grid = self.grid
        zero = torch.zeros(3, dtype=grid.dtype, device=grid.device)
        ub: dict[PatchName, BoundaryCondition] = {
            name: DirichletBC(zero) for name in grid.patches
        }
        pb: dict[PatchName, BoundaryCondition] = {
            name: ZeroGradientBC() for name in grid.patches
        }
        ub[Patch.Y_PLUS] = DirichletBC(
            torch.as_tensor(lid_speed, dtype=grid.dtype)
            * zero.new_tensor([1, 0, 0])
        )
        for patch in (Patch.Z_MINUS, Patch.Z_PLUS):
            ub[patch] = EmptyBC()
            pb[patch] = EmptyBC()
        velocity = correct_boundary(
            CellField.zeros(
                grid,
                dimVelocity,
                (3,),
                name=FieldName("U"),
                boundary_conditions=ub,
            )
        )
        pressure = correct_boundary(
            CellField.zeros(
                grid,
                dimKinematicPressure,
                name=FieldName("p"),
                boundary_conditions=pb,
            )
        )
        return FlowState(
            velocity, pressure, flux(velocity).with_name(FieldName("phi"))
        )

    def viscosity(self, nu: float | torch.Tensor) -> CellField:
        """Uniform laminar viscosity with zero-gradient boundaries."""
        return correct_boundary(
            CellField.uniform(
                self.grid,
                nu,
                dimViscosity,
                name=FieldName("nu"),
                boundary_conditions={
                    name: ZeroGradientBC() for name in self.grid.patches
                },
            )
        )

    def inputs(self, parameters: TensorState) -> SimpleInputs:
        """Bind ``(nu, lid_speed)`` to a SIMPLE algorithm and fields."""
        nu, lid_speed = parameters
        return SimpleInputs(
            Simple.from_config(
                SolverContext(self.schemes, self.solution), self.config
            ),
            self.flow_state(lid_speed),
            self.viscosity(nu),
        )

    def problem(
        self,
        setup: Callable[[TensorState], SimpleInputs] | None = None,
    ) -> SimpleProblem:
        """Problem on this grid with the default or a custom binding."""
        return SimpleProblem(self.grid, setup or self.inputs)


def make_cavity() -> Cavity:
    """Cavity on the default grid with linear Gauss schemes."""
    grid = make_grid()
    schemes = FvDiscretization(
        FvSchemesConfig.model_validate(
            {
                "gradSchemes": {"default": "Gauss linear"},
                "divSchemes": {"default": "Gauss linear"},
                "laplacianSchemes": {"default": "Gauss linear orthogonal"},
                "snGradSchemes": {"default": "orthogonal"},
                "interpolationSchemes": {"default": "linear"},
            }
        )
    )
    solution = SolverProvider(
        FvSolutionConfig.model_validate(
            {
                "solvers": {
                    name: {
                        "solver": "PBiCGStab",
                        "tolerance": 1e-12,
                        "relTol": 0,
                    }
                    for name in ("U", "p")
                },
                "relaxationFactors": {
                    "equations": {"U": 0.7},
                    "fields": {"p": 0.3},
                },
            }
        )
    )
    return Cavity(
        grid, schemes, solution, SIMPLEAlgorithm(pRefCell=0, pRefValue=0)
    )
