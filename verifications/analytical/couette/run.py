"""Plane Couette flow between a fixed wall and a moving wall.

``d^2 u/dy^2 = 0`` on ``y in [0, 1]``, with ``u(0) = 0`` and ``u(1) = 1``.
The velocity is the straight line ``u = y``.  Fluent and STAR-CCM+ use
this as the laminar Couette verification.

Run from the repository root:

    uv run python verifications/analytical/couette/run.py
"""

from __future__ import annotations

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
from gridfoam.utils.dimensions import dimVelocity

_N = 40
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "profile.png"


def main() -> None:
    """Solve the channel and write the straight profile."""
    y_coord, velocity = _solve()
    error = float((velocity - y_coord).abs().max())
    print(f"max |u - y| = {error:.3e}")
    if error > 1e-8:
        raise SystemExit("Couette profile left the straight line")
    _plot(y_coord, velocity)
    print(_PLOT)


def _mesh() -> IGrid:
    """One-cell column. Streamwise faces are empty."""
    domain = fluxel.BoundingBox((0.0, 0.0, 0.0), (0.1, 1.0, 0.1))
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


def _solve() -> tuple[Tensor, Tensor]:
    """``laplacian(u) = 0`` with the two wall speeds."""
    mesh = _mesh()
    data = torch.zeros(mesh.num_cells, dtype=mesh.dtype)
    zero = torch.zeros((), dtype=mesh.dtype)
    one = torch.ones((), dtype=mesh.dtype)
    patches: dict[PatchName, DirichletBC | EmptyBC] = {
        DomainBoundaryPatch.Y_MINUS: DirichletBC(zero),
        DomainBoundaryPatch.Y_PLUS: DirichletBC(one),
        DomainBoundaryPatch.X_MINUS: EmptyBC(),
        DomainBoundaryPatch.X_PLUS: EmptyBC(),
        DomainBoundaryPatch.Z_MINUS: EmptyBC(),
        DomainBoundaryPatch.Z_PLUS: EmptyBC(),
    }
    field = correct_boundary(
        CellField(
            mesh, data, dimension=dimVelocity, name=FieldName("u")
        ).with_boundary_conditions(patches)
    )
    matrix = laplacian(1.0, field, LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL)
    solver = KrylovSolverConfig(
        solver=SolverType.PCG,
        preconditioner=PreconditionerType.DIAGONAL,
        tolerance=1e-12,
        relTol=0.0,
        maxIter=200,
    )
    values, performance = solve(matrix, solver)
    if not performance.converged:
        raise RuntimeError("Couette did not converge")
    order = torch.argsort(mesh.cell_centers[:, 1])
    return mesh.cell_centers[order, 1], values[order]


def _plot(y_coord: Tensor, velocity: Tensor) -> None:
    """Straight line with the cell values on top of it."""
    y_line = torch.linspace(0.0, 1.0, 50)
    figure, axis = plt.subplots(figsize=(6.0, 5.0))
    axis.plot(
        y_line.numpy(),
        y_line.numpy(),
        color="black",
        linewidth=1.5,
        label="u = y",
    )
    axis.plot(
        velocity.numpy(),
        y_coord.numpy(),
        marker="o",
        linestyle="none",
        label="numerical",
    )
    axis.set_xlabel("u")
    axis.set_ylabel("y")
    axis.set_title("Plane Couette")
    axis.legend(loc="best")
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
