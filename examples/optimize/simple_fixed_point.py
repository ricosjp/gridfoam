"""Differentiate a small steady cavity through a fixed-point SIMPLE adjoint.

Run from the repository root:
    uv run python examples/optimize/simple_fixed_point.py

No VTK or CSV files are written. The objective is the mean x velocity in
the upper half of the cavity. Parameters are viscosity and lid speed.
"""

from __future__ import annotations

import fluxel
import torch

from gridfoam.adjoint import (
    FixedPointAdjoint,
    FlowState,
    IterationControl,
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
from gridfoam.meta.field_names import NU, PHI, PRESSURE, VELOCITY
from gridfoam.post.regions import BoxRegion, region_mean
from gridfoam.utils.dimensions import (
    dimKinematicPressure,
    dimVelocity,
    dimViscosity,
)


def build_problem() -> SimpleProblem:
    """Build fixed geometry once; bind (nu, lid_speed) anew on each replay."""
    manager = fluxel.FluxelManager(
        domain=fluxel.BoundingBox((0, 0, 0), (1, 1, 0.1)),
        base_res=(4, 4, 1),
        n_leaf_refinement=0,
    )
    grid = AxisProjectedGrid.create(
        manager.build_axis_projected_mesh(mesh_path=None, target_level=0),
        dtype=torch.float64,
        device=torch.device("cpu"),
    ).with_empty_patches((Patch.Z_MINUS, Patch.Z_PLUS))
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
    config = SIMPLEAlgorithm(pRefCell=0, pRefValue=0)

    def setup(parameters: TensorState) -> SimpleInputs:
        nu, lid_speed = parameters
        zero = torch.zeros(3, dtype=grid.dtype, device=grid.device)
        ub: dict[PatchName, BoundaryCondition] = {
            name: DirichletBC(zero) for name in grid.patches
        }
        pb: dict[PatchName, BoundaryCondition] = {
            name: ZeroGradientBC() for name in grid.patches
        }
        ub[Patch.Y_PLUS] = DirichletBC(lid_speed * zero.new_tensor([1, 0, 0]))
        for patch in (Patch.Z_MINUS, Patch.Z_PLUS):
            ub[patch] = EmptyBC()
            pb[patch] = EmptyBC()
        velocity = correct_boundary(
            CellField.zeros(
                grid,
                dimVelocity,
                (3,),
                name=VELOCITY,
                boundary_conditions=ub,
            )
        )
        pressure = correct_boundary(
            CellField.zeros(
                grid,
                dimKinematicPressure,
                name=PRESSURE,
                boundary_conditions=pb,
            )
        )
        viscosity = correct_boundary(
            CellField.uniform(
                grid,
                nu,
                dimViscosity,
                name=NU,
                boundary_conditions={
                    name: ZeroGradientBC() for name in grid.patches
                },
            )
        )
        return SimpleInputs(
            Simple.from_config(SolverContext(schemes, solution), config),
            FlowState(velocity, pressure, flux(velocity).with_name(PHI)),
            viscosity,
        )

    return SimpleProblem(grid, setup)


def main() -> None:
    problem = build_problem()
    log_nu = torch.tensor(-2.3, dtype=problem.grid.dtype, requires_grad=True)
    lid_speed = torch.tensor(1.0, dtype=problem.grid.dtype, requires_grad=True)
    parameters = (log_nu.exp(), lid_speed)
    method = FixedPointAdjoint(
        forward=IterationControl(max_iterations=1000, atol=1e-10, rtol=1e-9),
        backward=IterationControl(max_iterations=1000, atol=1e-10, rtol=1e-9),
    )
    result = method.solve(problem, parameters)
    flow = problem.reconstruct(result.state, parameters)
    selection = BoxRegion((0, 0.5, 0), (1, 1, 0.1)).select(problem.grid)
    mean_ux = region_mean(flow.velocity, selection, component=0)
    mean_ux.backward()
    assert log_nu.grad is not None and lid_speed.grad is not None
    assert result.diagnostics.backward is not None
    print(f"mean Ux: {mean_ux.item():.9g}")
    print(f"d(mean Ux)/d(log nu): {log_nu.grad.item():.9g}")
    print(f"d(mean Ux)/d(lid speed): {lid_speed.grad.item():.9g}")
    print(f"forward iterations: {result.diagnostics.forward.iterations}")
    print(f"adjoint iterations: {result.diagnostics.backward.iterations}")


if __name__ == "__main__":
    main()
