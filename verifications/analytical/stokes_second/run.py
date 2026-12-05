"""Stokes' second problem: an oscillating flat plate.

``du/dt = nu d^2 u/dy^2`` with ``nu = 1`` and wall speed ``cos(t)``.
The exact wave is ``exp(-k y) cos(t - k y)`` with
``k = sqrt(1/2)``.  The interior starts on that wave.

Run from the repository root:

    uv run python verifications/analytical/stokes_second/run.py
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
_HEIGHT = 8.0
_DT = 0.005
_K = math.sqrt(0.5)
_TIMES = (0.5 * math.pi, math.pi, 1.5 * math.pi)
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "profiles.png"


def main() -> None:
    """March the wave and write three phases."""
    snapshots = _advance()
    worst = 0.0
    for time, (y_coord, velocity) in snapshots.items():
        error = float((velocity - _exact(y_coord, time)).abs().max())
        worst = max(worst, error)
        print(f"t = {time:.3f}: max |u - exact| = {error:.3e}")
    # About 3x the observed 1.2e-3: a 5 % viscosity error fails.
    if worst > 4e-3:
        raise SystemExit("oscillating layer left the exact wave")
    _plot(snapshots)
    print(_PLOT)


def _mesh() -> IGrid:
    """One-cell column. The plate is ``y = 0``."""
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


def _exact(y_coord: Tensor, time: float) -> Tensor:
    """``exp(-k y) cos(t - k y)``."""
    phase = time - _K * y_coord
    return torch.exp(-_K * y_coord) * torch.cos(phase)


def _field() -> CellField:
    """Exact wave at ``t = 0``, with empty sides."""
    mesh = _mesh()
    data = _exact(mesh.cell_centers[:, 1], 0.0)
    one = torch.ones((), dtype=mesh.dtype)
    patches: dict[PatchName, DirichletBC | EmptyBC] = {
        DomainBoundaryPatch.Y_MINUS: DirichletBC(one),
        DomainBoundaryPatch.Y_PLUS: DirichletBC(
            _exact(torch.tensor(_HEIGHT), 0.0)
        ),
        DomainBoundaryPatch.X_MINUS: EmptyBC(),
        DomainBoundaryPatch.X_PLUS: EmptyBC(),
        DomainBoundaryPatch.Z_MINUS: EmptyBC(),
        DomainBoundaryPatch.Z_PLUS: EmptyBC(),
    }
    field = CellField(
        mesh, data, dimension=dimVelocity, name=FieldName("u")
    ).with_boundary_conditions(patches)
    return correct_boundary(field)


def _walls(field: CellField, time: float) -> CellField:
    """Replace the plate and the far Dirichlet value at ``time``."""
    boundary = field.boundary
    if boundary is None:
        raise RuntimeError("the wave has no boundary")
    patches = dict(boundary.patches)
    for name, place in (
        (DomainBoundaryPatch.Y_MINUS, 0.0),
        (DomainBoundaryPatch.Y_PLUS, _HEIGHT),
    ):
        patches[name] = DirichletBC(_exact(torch.tensor(place), time))
    updated = field.with_boundary_conditions(patches)
    return correct_boundary(updated)


def _advance() -> dict[float, tuple[Tensor, Tensor]]:
    """Euler steps. Boundaries are the exact wave at the new time."""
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
    # Each snapshot is compared at the time of its step, not the nominal
    # phase it is closest to: k pi / 2 is not a multiple of the step.
    targets = {int(round(time / _DT)) for time in _TIMES}
    for step in range(1, max(targets) + 1):
        time = step * _DT
        field = _walls(field, time)
        archived = field.store_old_time(_DT)
        matrix = ddt(archived, _DT, DdtScheme.EULER)
        matrix = matrix - laplacian(1.0, archived, scheme)
        data, performance = solve(matrix, solver)
        if not performance.converged:
            raise RuntimeError(f"wave did not converge at step {step}")
        field = correct_boundary(archived.with_data(data))
        if step in targets:
            order = torch.argsort(mesh.cell_centers[:, 1])
            snapshots[step * _DT] = (
                mesh.cell_centers[order, 1],
                field.data[order],
            )
    return snapshots


def _plot(snapshots: dict[float, tuple[Tensor, Tensor]]) -> None:
    """Velocity profiles at three phases of the oscillation."""
    y_line = torch.linspace(0.0, _HEIGHT, 400)
    figure, axis = plt.subplots(figsize=(6.0, 5.0))
    labeled = False
    for time, (y_coord, velocity) in snapshots.items():
        (line,) = axis.plot(
            _exact(y_line, time).numpy(),
            y_line.numpy(),
            linewidth=1.5,
            label=f"exact t = {time / math.pi:.2f} pi",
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
    axis.set_xlabel("u")
    axis.set_ylabel("y")
    axis.set_title("Stokes' second problem")
    axis.legend(loc="best")
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
