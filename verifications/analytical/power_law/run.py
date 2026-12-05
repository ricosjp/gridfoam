"""Power-law plane Poiseuille flow.

``nu = k |strain|^(n-1)`` on ``y in [0, 1]``, with no-slip walls and a
constant pressure gradient ``G``.  The exact profile is

``u = n/(n+1) (G/k)^(1/n) (h^((n+1)/n) - |y-h|^((n+1)/n))``

with ``h = 1/2``.  This is the channel check used for generalised
Newtonian models in commercial solvers and in rheology.

Run from the repository root:

    uv run python verifications/analytical/power_law/run.py
"""

from __future__ import annotations

from pathlib import Path

import fluxel
import matplotlib.pyplot as plt
import torch
from torch import Tensor

from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.operators.laplacian import laplacian
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import (
    KrylovSolverConfig,
    PatchName,
    PowerLawTransportConfig,
)
from gridfoam.meta.enums import (
    DomainBoundaryPatch,
    LaplacianScheme,
    PreconditionerType,
    SolverType,
    TransportModelType,
)
from gridfoam.meta.field_names import VELOCITY, FieldName
from gridfoam.physics.flow.viscosity import kinematic_viscosity
from gridfoam.utils.dimensions import dimVelocity

_N = 40
_G = 1.0
_K = 0.2
_EXPONENT = 0.5
_HALF = 0.5
_ITERS = 40
_RELAX = 0.5
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "profile.png"
_SCHEME = LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL
_ScalarBC = ZeroGradientBC | DirichletBC | EmptyBC
_EMPTY = (
    DomainBoundaryPatch.X_MINUS,
    DomainBoundaryPatch.X_PLUS,
    DomainBoundaryPatch.Z_MINUS,
    DomainBoundaryPatch.Z_PLUS,
)


def main() -> None:
    """Iterate the lagged viscosity and write the profile."""
    y_coord, velocity = _solve()
    exact = _exact(y_coord)
    error = float((velocity - exact).abs().max())
    print(f"max |u - power law| = {error:.3e}")
    if error > 2e-2:
        raise SystemExit("power-law profile left the exact channel")
    _plot(y_coord, velocity, exact)
    print(_PLOT)


def _exact(y_coord: Tensor) -> Tensor:
    """Closed-form power-law channel velocity."""
    power = (_EXPONENT + 1.0) / _EXPONENT
    scale = _EXPONENT / (_EXPONENT + 1.0) * (_G / _K) ** (1.0 / _EXPONENT)
    offset = torch.abs(y_coord - _HALF)
    return scale * (_HALF**power - offset**power)


def _solve() -> tuple[Tensor, Tensor]:
    """Fixed point of ``laplacian(nu(u), u) = -G``."""
    mesh = _mesh()
    model = PowerLawTransportConfig(
        type=TransportModelType.POWER_LAW,
        k=_K,
        n=_EXPONENT,
        nuMin=1.0e-6,
        nuMax=100.0,
    )
    speed = _exact(mesh.cell_centers[:, 1]) * 0.5
    for _ in range(_ITERS):
        viscosity = _viscosity(mesh, speed, model)
        updated = _momentum(mesh, viscosity)
        speed = (1.0 - _RELAX) * speed + _RELAX * updated
    order = torch.argsort(mesh.cell_centers[:, 1])
    return mesh.cell_centers[order, 1], speed[order]


def _viscosity(
    mesh: IGrid, speed: Tensor, model: PowerLawTransportConfig
) -> CellField:
    """Molecular viscosity of the current streamwise profile."""
    velocity = _vector(mesh, speed)
    nu = kinematic_viscosity(model, velocity)
    return correct_boundary(nu.with_boundary_conditions(_scalar_walls(True)))


def _momentum(mesh: IGrid, viscosity: CellField) -> Tensor:
    """One linear solve with the viscosity frozen."""
    unknown = correct_boundary(
        CellField.zeros(
            mesh,
            dimVelocity,
            name=FieldName("u"),
            boundary_conditions=_scalar_walls(False),
        )
    )
    matrix = laplacian(viscosity, unknown, _SCHEME)
    matrix = matrix.add_source(-_G * mesh.cell_volumes)
    values, performance = solve(matrix, _solver())
    if not performance.converged:
        raise RuntimeError("power-law momentum did not converge")
    return values


def _vector(mesh: IGrid, speed: Tensor) -> CellField:
    """Velocity ``(u(y), 0, 0)`` with no-slip walls."""
    data = torch.zeros(mesh.num_cells, 3, dtype=mesh.dtype)
    data[:, 0] = speed
    zero = torch.zeros(3, dtype=mesh.dtype)
    patches: dict[PatchName, DirichletBC | EmptyBC] = {
        DomainBoundaryPatch.Y_MINUS: DirichletBC(zero),
        DomainBoundaryPatch.Y_PLUS: DirichletBC(zero),
    }
    for name in _EMPTY:
        patches[name] = EmptyBC()
    return correct_boundary(
        CellField(
            mesh, data, dimension=dimVelocity, name=VELOCITY
        ).with_boundary_conditions(patches)
    )


def _scalar_walls(gradient: bool) -> dict[PatchName, _ScalarBC]:
    """Walls are zero-gradient for ``nu`` and no-slip for ``u``."""
    wall: ZeroGradientBC | DirichletBC
    wall = ZeroGradientBC() if gradient else DirichletBC(torch.zeros(()))
    patches: dict[PatchName, _ScalarBC] = {
        DomainBoundaryPatch.Y_MINUS: wall,
        DomainBoundaryPatch.Y_PLUS: wall,
    }
    for name in _EMPTY:
        patches[name] = EmptyBC()
    return patches


def _mesh() -> IGrid:
    """One-cell column. Streamwise and spanwise faces are empty."""
    domain = fluxel.BoundingBox((0.0, 0.0, 0.0), (0.1, 1.0, 0.1))
    manager = fluxel.FluxelManager(domain, (1, _N, 1), 0)
    built = manager.build_axis_projected_mesh(
        mesh_path=None, target_level=0, refinement_regions=[]
    )
    mesh = AxisProjectedGrid.create(
        built, dtype=torch.float64, device=torch.device("cpu")
    )
    return mesh.with_empty_patches(_EMPTY)


def _solver() -> KrylovSolverConfig:
    """Scalar Laplacian solver."""
    return KrylovSolverConfig(
        solver=SolverType.PCG,
        preconditioner=PreconditionerType.DIAGONAL,
        tolerance=1e-12,
        relTol=0.0,
        maxIter=400,
    )


def _plot(y_coord: Tensor, velocity: Tensor, exact: Tensor) -> None:
    """Exact power-law profile with the cell values on top."""
    figure, axis = plt.subplots(figsize=(6.0, 5.0))
    axis.plot(
        exact.numpy(),
        y_coord.numpy(),
        color="black",
        linewidth=1.5,
        label="exact",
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
    axis.set_title(f"Power-law Poiseuille, n = {_EXPONENT}")
    axis.legend(loc="best")
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
