"""One-dimensional P1 absorption and emission in an isothermal slab."""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from verifications._common import (
    box_grid,
    pcg_dic_solver,
    save_figure,
    steady_upwind_schemes,
)
from verifications._report import write_table

from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC
from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolvePass, SolverContext
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import FvSolutionConfig
from gridfoam.meta.config.property import RadiationConfig
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.field_names import INCIDENT_RADIATION, TEMPERATURE
from gridfoam.physics.heat.radiation import (
    correct_radiation,
    create_radiation_state,
)
from gridfoam.utils.dimensions import (
    dimEnergyFlux,
    dimTemperature,
    dimVolumetricFlux,
)

_FIGURE = Path(__file__).with_name("plots") / "slab.png"


def measure(n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve with zero incident radiation at both ends."""
    empty = (Patch.X_MINUS, Patch.X_PLUS, Patch.Z_MINUS, Patch.Z_PLUS)
    grid = box_grid((1, n, 1), (0.1, 1.0, 0.1), empty=empty)
    cfg = RadiationConfig.model_validate(
        {"model": "P1", "a": 1.0, "e": 1.0, "sigmaEff": 1.0}
    )
    y = grid.cell_centers[:, 1].sort()
    initial = CellField.zeros(
        grid,
        dimEnergyFlux,
        name=INCIDENT_RADIATION,
        boundary_conditions={
            patch: EmptyBC() if patch in empty else DirichletBC(torch.zeros(()))
            for patch in grid.patches
        },
    )
    state = create_radiation_state(grid, cfg, initial)
    assert state is not None
    temperature = CellField.uniform(
        grid, 300.0, dimTemperature, name=TEMPERATURE
    )
    solvers = FvSolutionConfig.model_validate(
        {"solvers": {"G": pcg_dic_solver()}, "SIMPLE": {}}
    )
    ctx = SolverContext(steady_upwind_schemes(), SolverProvider(solvers))
    result, performance = correct_radiation(
        state,
        temperature,
        FaceField.zeros(grid, dimVolumetricFlux),
        ctx,
        SolvePass(),
    )
    if not performance.converged:
        raise RuntimeError("P1 solve did not converge")
    scale = 4 * cfg.sigma * 300**4
    reference = 1 - torch.cosh(2 * y.values - 1) / math.cosh(1)
    return y.values, result.G.data[y.indices] / scale, reference


def main() -> None:
    """Require second-order convergence of the normalized incident radiation."""
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    rows = []
    previous = None
    for n in (8, 16, 32, 64):
        y, g, exact = measure(n)
        diff = (g - exact).abs()
        error = float(diff.max())
        order = math.log2(previous / error) if previous else None
        print(n, error, order)
        if not math.isfinite(error) or (
            n >= 32 and order is not None and order < 1.9
        ):
            raise SystemExit("P1 slab lost second-order accuracy")
        rows.append([n, f"{error:.3g}", f"{order:.2f}" if order else "—"])
        previous = error
        axes[1].plot(y, diff, label=str(n))
    axes[0].plot(y, exact, "k-", label="Exact")
    axes[0].plot(y[::3], g[::3], "o", label="64 cells")
    axes[0].set(xlabel="y", ylabel="G / (4 σ T⁴)")
    axes[1].set(xlabel="y", ylabel="Absolute error", yscale="log")
    for axis in axes:
        axis.legend()
    save_figure(figure, _FIGURE)
    write_table(_FIGURE, ["Cells", "Maximum error", "Order"], rows)


if __name__ == "__main__":
    main()
