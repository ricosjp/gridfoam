"""Bingham plane Poiseuille flow.

Herschel-Bulkley with ``n = 1`` is a Bingham fluid,
``tau = tau0 + k |strain|`` once ``|tau|`` exceeds ``tau0``.  The channel
``y in [0, 1]`` then has a rigid plug around the centreline.  Yield-stress
channel flow is a standard commercial-solver and rheology check.

Run from the repository root:

    uv run python verifications/analytical/herschel_bulkley/run.py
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
    HerschelBulkleyTransportConfig,
    KrylovSolverConfig,
    PatchName,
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
_K = 0.05
_TAU0 = 0.2
_NU0 = 1000.0
_HALF = 0.5
_ITERS = 80
_RELAX = 0.3
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "profile.png"
_SCHEME = LaplacianScheme.GAUSS_HARMONIC_ORTHOGONAL
_EMPTY = (
    DomainBoundaryPatch.X_MINUS,
    DomainBoundaryPatch.X_PLUS,
    DomainBoundaryPatch.Z_MINUS,
    DomainBoundaryPatch.Z_PLUS,
)


def main() -> None:
    """Iterate the lagged viscosity and write the plug profile."""
    y_coord, velocity = _solve()
    exact = _exact(y_coord)
    error = float((velocity - exact).abs().max())
    print(f"max |u - Bingham| = {error:.3e}")
    if error > 5e-2:
        raise SystemExit("Bingham profile left the exact plug")
    _plot(y_coord, velocity, exact)
    print(_PLOT)


def _exact(y_coord: Tensor) -> Tensor:
    """Plug where ``G |y-1/2| <= tau0``, sheared flow outside it."""
    y_yield = _HALF - _TAU0 / _G
    plug = (_G * (_HALF * y_yield - 0.5 * y_yield**2) - _TAU0 * y_yield) / _K
    local = torch.where(y_coord <= _HALF, y_coord, 1.0 - y_coord)
    shear = (_G * (_HALF * local - 0.5 * local**2) - _TAU0 * local) / _K
    inside = torch.abs(y_coord - _HALF) <= (_TAU0 / _G)
    return torch.where(inside, plug, shear)


def _solve() -> tuple[Tensor, Tensor]:
    """Fixed point of ``laplacian(nu(u), u) = -G``."""
    mesh = _mesh()
    model = HerschelBulkleyTransportConfig(
        type=TransportModelType.HERSCHEL_BULKLEY,
        k=_K,
        n=1.0,
        tau0=_TAU0,
        nu0=_NU0,
    )
    speed = _exact(mesh.cell_centers[:, 1]) * 0.5
    for _ in range(_ITERS):
        viscosity = _viscosity(mesh, speed, model)
        updated = _momentum(mesh, viscosity)
        speed = (1.0 - _RELAX) * speed + _RELAX * updated
    order = torch.argsort(mesh.cell_centers[:, 1])
    return mesh.cell_centers[order, 1], speed[order]


def _viscosity(
    mesh: IGrid, speed: Tensor, model: HerschelBulkleyTransportConfig
) -> CellField:
    """Molecular viscosity of the current streamwise profile."""
    data = torch.zeros(mesh.num_cells, 3, dtype=mesh.dtype)
    data[:, 0] = speed
    zero = torch.zeros(3, dtype=mesh.dtype)
    patches: dict[PatchName, DirichletBC | EmptyBC] = {
        DomainBoundaryPatch.Y_MINUS: DirichletBC(zero),
        DomainBoundaryPatch.Y_PLUS: DirichletBC(zero),
    }
    for name in _EMPTY:
        patches[name] = EmptyBC()
    velocity = correct_boundary(
        CellField(
            mesh, data, dimension=dimVelocity, name=VELOCITY
        ).with_boundary_conditions(patches)
    )
    nu = kinematic_viscosity(model, velocity)
    walls = _scalar_walls(True)
    return correct_boundary(nu.with_boundary_conditions(walls))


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
        raise RuntimeError("Bingham momentum did not converge")
    return values


def _scalar_walls(
    gradient: bool,
) -> dict[PatchName, ZeroGradientBC | DirichletBC | EmptyBC]:
    """Walls are zero-gradient for ``nu`` and no-slip for ``u``."""
    wall: ZeroGradientBC | DirichletBC
    wall = ZeroGradientBC() if gradient else DirichletBC(torch.zeros(()))
    patches: dict[PatchName, ZeroGradientBC | DirichletBC | EmptyBC] = {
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
        tolerance=1e-10,
        relTol=0.0,
        maxIter=800,
    )


def _plot(y_coord: Tensor, velocity: Tensor, exact: Tensor) -> None:
    """Exact plug profile with the cell values on top."""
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
    axis.set_title("Bingham Poiseuille")
    axis.legend(loc="best")
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
