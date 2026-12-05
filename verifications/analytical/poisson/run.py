"""Unit-square Poisson problem with a sine solution.

``-laplacian(psi) = 2 pi^2 sin(pi x) sin(pi y)`` and ``psi = 0`` on the
boundary, so ``psi = sin(pi x) sin(pi y)``.  The figure is the centreline
``y = 0.5``.

Run from the repository root:

    uv run python verifications/analytical/poisson/run.py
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
from gridfoam.utils.dimensions import dimless

_N = 33
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "centreline.png"


def main() -> None:
    """Solve the Poisson problem and write the centreline."""
    x_coord, values, exact = _solve()
    error = float((values - exact).abs().max())
    print(f"max |psi - sin| = {error:.3e}")
    if error > 1e-2:
        raise SystemExit("Poisson centreline left the sine")
    _plot(x_coord, values)
    print(_PLOT)


def _mesh() -> IGrid:
    """Unit square, one cell thick, with the spanwise faces left empty."""
    domain = fluxel.BoundingBox((0.0, 0.0, 0.0), (1.0, 1.0, 0.1))
    manager = fluxel.FluxelManager(domain, (_N, _N, 1), 0)
    built = manager.build_axis_projected_mesh(
        mesh_path=None, target_level=0, refinement_regions=[]
    )
    mesh = AxisProjectedGrid.create(
        built, dtype=torch.float64, device=torch.device("cpu")
    )
    return mesh.with_empty_patches(
        (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS),
    )


def _solve() -> tuple[Tensor, Tensor, Tensor]:
    """``laplacian(psi) = -2 pi^2 sin(pi x) sin(pi y)``."""
    mesh = _mesh()
    zero = torch.zeros((), dtype=mesh.dtype)
    data = torch.zeros(mesh.num_cells, dtype=mesh.dtype)
    patches: dict[PatchName, DirichletBC | EmptyBC] = {
        DomainBoundaryPatch.X_MINUS: DirichletBC(zero),
        DomainBoundaryPatch.X_PLUS: DirichletBC(zero),
        DomainBoundaryPatch.Y_MINUS: DirichletBC(zero),
        DomainBoundaryPatch.Y_PLUS: DirichletBC(zero),
        DomainBoundaryPatch.Z_MINUS: EmptyBC(),
        DomainBoundaryPatch.Z_PLUS: EmptyBC(),
    }
    field = correct_boundary(
        CellField(
            mesh, data, dimension=dimless, name=FieldName("psi")
        ).with_boundary_conditions(patches)
    )
    centers = mesh.cell_centers
    sine = torch.sin(math.pi * centers[:, 0]) * torch.sin(
        math.pi * centers[:, 1]
    )
    matrix = laplacian(1.0, field, LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL)
    matrix = matrix.add_source(-2.0 * math.pi**2 * sine * mesh.cell_volumes)
    solver = KrylovSolverConfig(
        solver=SolverType.PCG,
        preconditioner=PreconditionerType.DIAGONAL,
        tolerance=1e-12,
        relTol=0.0,
        maxIter=500,
    )
    values, performance = solve(matrix, solver)
    if not performance.converged:
        raise RuntimeError("Poisson did not converge")
    row = torch.round(centers[:, 1] * _N - 0.5).to(torch.long) == _N // 2
    order = torch.argsort(centers[row, 0])
    return centers[row, 0][order], values[row][order], sine[row][order]


def _plot(x_coord: Tensor, values: Tensor) -> None:
    """Sine at ``y = 0.5`` with the cell values on top of it."""
    x_line = torch.linspace(0.0, 1.0, 200)
    exact = torch.sin(math.pi * x_line)
    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    axis.plot(
        x_line.numpy(),
        exact.numpy(),
        color="black",
        linewidth=1.5,
        label="sin(pi x) sin(pi y)",
    )
    axis.plot(
        x_coord.numpy(),
        values.numpy(),
        marker="o",
        linestyle="none",
        label="numerical",
    )
    axis.set_xlabel("x")
    axis.set_ylabel("psi")
    axis.set_title("Poisson centreline, y = 0.5")
    axis.legend(loc="best")
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
