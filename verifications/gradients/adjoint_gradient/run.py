"""Fixed-point adjoint gradient against central finite differences.

A steady lid-driven cavity at ``Re = 10`` on an ``8 x 8`` mesh is solved
by SIMPLE to a tight tolerance.  The objective is the mean x velocity in
the upper half of the cavity.  ``FixedPointAdjoint`` returns its
derivative with respect to ``log(nu)`` and the lid speed.  Each is
compared to the central difference

    (J(p + h) - J(p - h)) / (2 h)

for a sweep of ``h``.  The truncation error of the difference falls as
``h^2`` until round-off and the forward-solve tolerance take over, so
the relative mismatch must also fall as ``h^2`` and reach a small floor.

Run from the repository root:

    uv run python -m verifications.gradients.adjoint_gradient.run
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import Tensor
from verifications._common import box_grid, save_figure
from verifications._report import write_table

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

_N = 8
_LOG_NU = math.log(0.1)
_LID = 1.0
_STEPS = (1e-1, 1e-2, 1e-3, 1e-4)
_CONTROL = IterationControl(max_iterations=3000, atol=1e-13, rtol=1e-12)
# Relative mismatch accepted at the best step, and the smallest slope
# accepted between the first two steps (truncation-dominated region).
_FLOOR = 1e-6
_MIN_SLOPE = 1.8
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "taylor.png"


def main() -> None:
    """Compare the adjoint gradient with central differences."""
    problem = _problem()
    method = FixedPointAdjoint(forward=_CONTROL, backward=_CONTROL)
    selection = BoxRegion((0.0, 0.5, 0.0), (1.0, 1.0, 0.1)).select(problem.grid)

    def objective(log_nu: Tensor, lid: Tensor) -> Tensor:
        parameters = (log_nu.exp(), lid)
        result = method.solve(problem, parameters)
        flow = problem.reconstruct(result.state, parameters)
        return region_mean(flow.velocity, selection, component=0)

    log_nu = torch.tensor(_LOG_NU, dtype=torch.float64, requires_grad=True)
    lid = torch.tensor(_LID, dtype=torch.float64, requires_grad=True)
    value = objective(log_nu, lid)
    value.backward()
    assert log_nu.grad is not None and lid.grad is not None
    adjoint = {"log(nu)": float(log_nu.grad), "lid speed": float(lid.grad)}
    print(f"J = {float(value):.12g}")

    mismatch: dict[str, list[float]] = {name: [] for name in adjoint}
    with torch.no_grad():
        for step in _STEPS:
            for name, shift in (
                ("log(nu)", (step, 0.0)),
                ("lid speed", (0.0, step)),
            ):
                plus = objective(
                    torch.tensor(_LOG_NU + shift[0], dtype=torch.float64),
                    torch.tensor(_LID + shift[1], dtype=torch.float64),
                )
                minus = objective(
                    torch.tensor(_LOG_NU - shift[0], dtype=torch.float64),
                    torch.tensor(_LID - shift[1], dtype=torch.float64),
                )
                central = float(plus - minus) / (2.0 * step)
                relative = abs(central - adjoint[name]) / abs(central)
                mismatch[name].append(relative)
                print(
                    f"h = {step:.0e}  dJ/d{name}: adjoint "
                    f"{adjoint[name]:.12e}  central {central:.12e}  "
                    f"relative {relative:.2e}"
                )

    failed = []
    for name, values in mismatch.items():
        slope = math.log10(values[0] / values[1])
        print(f"{name}: best relative {min(values):.2e}, slope {slope:.2f}")
        if min(values) > _FLOOR or slope < _MIN_SLOPE:
            failed.append(name)
    write_table(
        _PLOT,
        ["Parameter", "Initial slope", "Best relative gap", "Limit"],
        [
            (
                name,
                f"{math.log10(values[0] / values[1]):.2f}",
                f"{min(values):.2g}",
                f"{_FLOOR:g}",
            )
            for name, values in mismatch.items()
        ],
    )
    if failed:
        raise SystemExit(
            "adjoint gradient disagrees with finite differences: "
            + ", ".join(failed)
        )
    _plot(mismatch)
    print(_PLOT)


def _problem() -> SimpleProblem:
    """Cavity geometry and schemes; ``(nu, lid)`` are bound per replay."""
    grid = box_grid(
        (_N, _N, 1), (1.0, 1.0, 0.1), empty=(Patch.Z_MINUS, Patch.Z_PLUS)
    )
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
                        "tolerance": 1e-14,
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
        velocity_bc: dict[PatchName, BoundaryCondition] = {
            name: DirichletBC(zero) for name in grid.patches
        }
        pressure_bc: dict[PatchName, BoundaryCondition] = {
            name: ZeroGradientBC() for name in grid.patches
        }
        velocity_bc[Patch.Y_PLUS] = DirichletBC(
            lid_speed * zero.new_tensor([1.0, 0.0, 0.0])
        )
        for patch in (Patch.Z_MINUS, Patch.Z_PLUS):
            velocity_bc[patch] = EmptyBC()
            pressure_bc[patch] = EmptyBC()
        velocity = correct_boundary(
            CellField.zeros(
                grid,
                dimVelocity,
                (3,),
                name=VELOCITY,
                boundary_conditions=velocity_bc,
            )
        )
        pressure = correct_boundary(
            CellField.zeros(
                grid,
                dimKinematicPressure,
                name=PRESSURE,
                boundary_conditions=pressure_bc,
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


def _plot(mismatch: dict[str, list[float]]) -> None:
    """Relative mismatch against ``h`` with a slope-2 guide."""
    steps = torch.tensor(_STEPS, dtype=torch.float64).numpy()
    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    for (name, values), marker in zip(
        mismatch.items(), ("o", "s"), strict=True
    ):
        axis.loglog(steps, values, marker=marker, label=f"dJ/d {name}")
    start = max(values[0] for values in mismatch.values())
    axis.loglog(
        steps,
        start * 1.6 * (steps / steps[0]) ** 2,
        color="gray",
        linestyle=":",
        linewidth=1.0,
        label="slope 2",
    )
    axis.set_xlabel("finite-difference step h")
    axis.set_ylabel("|central - adjoint| / |central|")
    axis.set_title("Adjoint gradient against central differences")
    axis.legend(loc="best")
    axis.grid(True, which="both", alpha=0.3)
    figure.tight_layout()
    save_figure(figure, _PLOT)


if __name__ == "__main__":
    main()
