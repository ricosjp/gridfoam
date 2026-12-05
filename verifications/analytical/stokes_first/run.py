"""Stokes' first problem: an impulsively started flat plate.

``du/dt = nu d^2 u/dy^2`` with ``u(0, t) = 1``, fluid at rest at infinity,
and ``nu = 1``.  The solution is ``erfc(y / (2 sqrt(nu t)))``.  Theory
guides of commercial incompressible solvers use this profile.

Run from the repository root:

    uv run python verifications/analytical/stokes_first/run.py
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
from gridfoam.meta.field_names import FieldName
from gridfoam.utils.dimensions import dimVelocity

_N = 80
_HEIGHT = 2.0
_DT = 0.0005
_TIMES = (0.02, 0.05, 0.1)
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "profiles.png"


def main() -> None:
    """Integrate the Rayleigh problem and write the growing layer."""
    snapshots = _advance()
    worst = 0.0
    for time, (y_coord, velocity) in snapshots.items():
        error = float((velocity - _exact(y_coord, time)).abs().max())
        worst = max(worst, error)
        print(f"t = {time}: max |u - erfc| = {error:.3e}")
    # About 1.5x the observed 4.5e-3: a 5 % viscosity error fails.
    if worst > 7e-3:
        raise SystemExit("Stokes layer left the error function")
    _plot(snapshots)
    print(_PLOT)


def _mesh() -> IGrid:
    """A tall one-cell column. The plate is ``y = 0``."""
    domain = fluxel.BoundingBox((0.0, 0.0, 0.0), (0.1, _HEIGHT, 0.1))
    manager = fluxel.FluxelManager(domain, (1, _N, 1), 0)
    built = manager.build_axis_projected_mesh(
        mesh_path=None, target_level=0, refinement_regions=[]
    )
    mesh = AxisProjectedGrid.create(
        built, dtype=torch.float64, device=torch.device("cpu")
    )
    return mesh.with_empty_patches(
        (
            DomainBoundaryPatch.X_MINUS,
            DomainBoundaryPatch.X_PLUS,
            DomainBoundaryPatch.Z_MINUS,
            DomainBoundaryPatch.Z_PLUS,
        ),
    )


def _field() -> CellField:
    """Fluid at rest. The plate speed is the bottom Dirichlet value."""
    mesh = _mesh()
    data = torch.zeros(mesh.num_cells, dtype=mesh.dtype)
    zero = torch.zeros((), dtype=mesh.dtype)
    one = torch.ones((), dtype=mesh.dtype)
    patches: dict[PatchName, DirichletBC | EmptyBC] = {
        DomainBoundaryPatch.Y_MINUS: DirichletBC(one),
        DomainBoundaryPatch.Y_PLUS: DirichletBC(zero),
        DomainBoundaryPatch.X_MINUS: EmptyBC(),
        DomainBoundaryPatch.X_PLUS: EmptyBC(),
        DomainBoundaryPatch.Z_MINUS: EmptyBC(),
        DomainBoundaryPatch.Z_PLUS: EmptyBC(),
    }
    field = CellField(
        mesh, data, dimension=dimVelocity, name=FieldName("u")
    ).with_boundary_conditions(patches)
    return correct_boundary(field)


def _advance() -> dict[float, tuple[Tensor, Tensor]]:
    """Euler steps of ``ddt(u) - laplacian(u) = 0``."""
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
    for step in range(1, max(targets) + 1):
        archived = field.store_old_time(_DT)
        matrix = ddt(archived, _DT, DdtScheme.EULER)
        matrix = matrix - laplacian(1.0, archived, scheme)
        data, performance = solve(matrix, solver)
        if not performance.converged:
            raise RuntimeError(f"Stokes did not converge at step {step}")
        field = correct_boundary(archived.with_data(data))
        if step in targets:
            time = targets[step]
            order = torch.argsort(mesh.cell_centers[:, 1])
            snapshots[time] = (mesh.cell_centers[order, 1], field.data[order])
    return snapshots


def _exact(y_coord: Tensor, time: float) -> Tensor:
    """``erfc(y / (2 sqrt(nu t)))`` at ``nu = 1``."""
    argument = y_coord / (2.0 * math.sqrt(time))
    return torch.erfc(argument)


def _plot(snapshots: dict[float, tuple[Tensor, Tensor]]) -> None:
    """One error-function layer per saved time."""
    y_line = torch.linspace(0.0, _HEIGHT, 300)
    figure, axis = plt.subplots(figsize=(6.0, 5.0))
    labeled = False
    for time, (y_coord, velocity) in snapshots.items():
        (line,) = axis.plot(
            _exact(y_line, time).numpy(),
            y_line.numpy(),
            linewidth=1.5,
            label=f"exact t = {time}",
        )
        axis.plot(
            velocity.numpy(),
            y_coord.numpy(),
            marker="o",
            linestyle="none",
            markevery=4,
            color=line.get_color(),
            label="numerical" if not labeled else None,
        )
        labeled = True
    axis.set_xlim(-0.05, 1.05)
    axis.set_xlabel("u")
    axis.set_ylabel("y")
    axis.set_title("Stokes' first problem")
    axis.legend(loc="best")
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
