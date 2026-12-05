"""Decay of ``sin(pi x)`` by a constant diffusivity.

``dT/dt = nu d^2 T/dx^2`` on ``x in [0, 1]`` with ``T = 0`` at both ends
and ``nu = 1``.  The solution is ``sin(pi x) exp(-pi^2 t)``.

Run from the repository root:

    uv run python verifications/analytical/diffusion/run.py
"""

from __future__ import annotations

import math
from pathlib import Path

import fluxel
import matplotlib.pyplot as plt
import torch
from torch import Tensor

from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.operators.ddt import ddt
from gridfoam.fv.operators.laplacian import laplacian
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import KrylovSolverConfig, PatchName
from gridfoam.meta.enums import (
    DdtScheme,
    DomainBoundaryPatch,
    LaplacianScheme,
    PreconditionerType,
    SolverType,
)
from gridfoam.meta.field_names import TEMPERATURE
from gridfoam.utils.dimensions import dimTemperature

_N = 64
_DT = 0.001
_TIMES = (0.02, 0.05, 0.1)
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "decay.png"


def main() -> None:
    """Integrate the heat equation and write the decaying sine."""
    snapshots = _advance()
    worst = 0.0
    for time, (x_coord, values) in snapshots.items():
        exact = _exact(x_coord, time)
        error = float((values - exact).abs().max())
        worst = max(worst, error)
        print(f"t = {time}: max |T - exact| = {error:.3e}")
    # About 2x the observed 1.9e-3: a 5 % diffusivity error fails.
    if worst > 4e-3:
        raise SystemExit("diffusion left the decaying sine")
    _plot(snapshots)
    print(_PLOT)


def _mesh() -> IGrid:
    """One-cell rod. The unused directions are empty."""
    domain = fluxel.BoundingBox((0.0, 0.0, 0.0), (1.0, 0.1, 0.1))
    manager = fluxel.FluxelManager(domain, (_N, 1, 1), 0)
    built = manager.build_axis_projected_mesh(
        mesh_path=None, target_level=0, refinement_regions=[]
    )
    mesh = AxisProjectedGrid.create(
        built, dtype=torch.float64, device=torch.device("cpu")
    )
    return mesh.with_empty_patches(
        (
            DomainBoundaryPatch.Y_MINUS,
            DomainBoundaryPatch.Y_PLUS,
            DomainBoundaryPatch.Z_MINUS,
            DomainBoundaryPatch.Z_PLUS,
        ),
    )


def _field() -> CellField:
    """``sin(pi x)`` with zero ends."""
    mesh = _mesh()
    data = torch.sin(math.pi * mesh.cell_centers[:, 0])
    zero = torch.zeros((), dtype=mesh.dtype)
    patches: dict[PatchName, DirichletBC | EmptyBC] = {
        DomainBoundaryPatch.X_MINUS: DirichletBC(zero),
        DomainBoundaryPatch.X_PLUS: DirichletBC(zero),
        DomainBoundaryPatch.Y_MINUS: EmptyBC(),
        DomainBoundaryPatch.Y_PLUS: EmptyBC(),
        DomainBoundaryPatch.Z_MINUS: EmptyBC(),
        DomainBoundaryPatch.Z_PLUS: EmptyBC(),
    }
    field = CellField(
        mesh, data, dimension=dimTemperature, name=TEMPERATURE
    ).with_boundary_conditions(patches)
    return correct_boundary(field)


def _advance() -> dict[float, tuple[Tensor, Tensor]]:
    """Euler steps of ``ddt(T) - laplacian(T) = 0``."""
    field = _field()
    mesh = field.grid
    solver = KrylovSolverConfig(
        solver=SolverType.PCG,
        preconditioner=PreconditionerType.DIAGONAL,
        tolerance=1e-10,
        relTol=0.0,
        maxIter=200,
    )
    scheme = LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL
    snapshots: dict[float, tuple[Tensor, Tensor]] = {}
    targets = {int(round(time / _DT)): time for time in _TIMES}
    steps = max(targets)
    for step in range(1, steps + 1):
        archived = field.store_old_time(_DT)
        matrix = ddt(archived, _DT, DdtScheme.EULER) - laplacian(
            1.0, archived, scheme
        )
        data, performance = solve(matrix, solver)
        if not performance.converged:
            raise RuntimeError(f"diffusion did not converge at step {step}")
        field = correct_boundary(archived.with_data(data))
        if step in targets:
            time = targets[step]
            order = torch.argsort(mesh.cell_centers[:, 0])
            snapshots[time] = (
                mesh.cell_centers[order, 0],
                field.data[order],
            )
    return snapshots


def _exact(x_coord: Tensor, time: float) -> Tensor:
    """``sin(pi x) exp(-pi^2 t)``."""
    return torch.sin(math.pi * x_coord) * math.exp(-(math.pi**2) * time)


def _plot(snapshots: dict[float, tuple[Tensor, Tensor]]) -> None:
    """One decaying sine per saved time."""
    x_line = torch.linspace(0.0, 1.0, 200)
    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    labeled = False
    for time, (x_coord, values) in snapshots.items():
        exact = _exact(x_line, time)
        (line,) = axis.plot(
            x_line.numpy(),
            exact.numpy(),
            linewidth=1.5,
            label=f"exact t = {time}",
        )
        axis.plot(
            x_coord.numpy(),
            values.numpy(),
            marker="o",
            linestyle="none",
            markevery=4,
            color=line.get_color(),
            label="numerical" if not labeled else None,
        )
        labeled = True
    axis.set_xlabel("x")
    axis.set_ylabel("T")
    axis.set_title("Diffusion of sin(pi x)")
    axis.legend(loc="best")
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
