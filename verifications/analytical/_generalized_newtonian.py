"""Plane Poiseuille flow of a generalized Newtonian fluid.

Shared by the ``power_law``, ``cross_power_law`` and ``herschel_bulkley``
checks.  The channel ``y in [0, 1]`` has no-slip walls and a constant
pressure gradient ``G``; the viscosity is lagged one fixed-point
iteration behind the velocity.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import Tensor
from verifications._common import box_grid, save_figure

from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.operators.laplacian import laplacian
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import KrylovSolverConfig, PatchName
from gridfoam.meta.config.property import TransportConfig
from gridfoam.meta.enums import (
    DomainBoundaryPatch,
    LaplacianScheme,
    PreconditionerType,
    SolverType,
)
from gridfoam.meta.field_names import VELOCITY, FieldName
from gridfoam.physics.flow.viscosity import kinematic_viscosity
from gridfoam.utils.dimensions import dimVelocity

CELLS = 40
GRADIENT = 1.0
HALF = 0.5
EMPTY = (
    DomainBoundaryPatch.X_MINUS,
    DomainBoundaryPatch.X_PLUS,
    DomainBoundaryPatch.Z_MINUS,
    DomainBoundaryPatch.Z_PLUS,
)

type _ScalarBC = ZeroGradientBC | DirichletBC | EmptyBC


def solve_channel(
    model: TransportConfig,
    *,
    initial: Callable[[Tensor], Tensor],
    iterations: int,
    relax: float,
    scheme: LaplacianScheme,
    solver: KrylovSolverConfig,
    label: str,
    tolerance: float = 1.0e-8,
) -> tuple[Tensor, Tensor, int]:
    """Return the fixed point of ``laplacian(nu(u), u) = -G``.

    Parameters
    ----------
    model : TransportConfig
        Viscosity model.
    initial : callable
        Starting speed as a function of the cell heights.
    iterations : int
        Maximum number of lagged-viscosity iterations.
    relax : float
        Under-relaxation of each new speed.
    scheme : LaplacianScheme
        Laplacian interpolation of the viscosity.
    solver : KrylovSolverConfig
        Linear solver of each momentum solve.
    label : str
        Model name used in the convergence error.
    tolerance : float, optional
        Stopping threshold on ``max |u_new - u|``.

    Returns
    -------
    tuple of (Tensor, Tensor, int)
        Cell heights, streamwise speed ordered by height, and the number
        of fixed-point iterations taken.

    Raises
    ------
    RuntimeError
        The fixed-point iteration did not meet ``tolerance`` within
        ``iterations`` steps.
    """
    mesh = box_grid((1, CELLS, 1), (0.1, 1.0, 0.1), empty=EMPTY)
    speed = initial(mesh.cell_centers[:, 1])
    change = float("inf")
    steps = 0
    while steps < iterations:
        steps += 1
        viscosity = _viscosity(mesh, speed, model)
        updated = _momentum(mesh, viscosity, scheme, solver, label)
        change = float((updated - speed).abs().max())
        speed = (1.0 - relax) * speed + relax * updated
        if change < tolerance:
            break
    else:
        raise RuntimeError(
            f"{label} did not converge in {iterations} iterations "
            f"(last change {change:.3e})"
        )
    order = torch.argsort(mesh.cell_centers[:, 1])
    return mesh.cell_centers[order, 1], speed[order], steps


def diagonal_pcg(tolerance: float, max_iter: int) -> KrylovSolverConfig:
    """Return a diagonally preconditioned CG solver.

    Parameters
    ----------
    tolerance : float
        Absolute residual tolerance.
    max_iter : int
        Iteration cap.

    Returns
    -------
    KrylovSolverConfig
        The solver settings.
    """
    return KrylovSolverConfig(
        solver=SolverType.PCG,
        preconditioner=PreconditionerType.DIAGONAL,
        tolerance=tolerance,
        relTol=0.0,
        maxIter=max_iter,
    )


def plot_channel(
    y_coord: Tensor, velocity: Tensor, exact: Tensor, title: str, path: Path
) -> None:
    """Write the reference profile with the cell values on top.

    Parameters
    ----------
    y_coord : Tensor
        Cell heights.
    velocity : Tensor
        Computed speed.
    exact : Tensor
        Reference speed at the cell heights.
    title : str
        Plot title.
    path : pathlib.Path
        Destination PNG.
    """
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
    axis.set_title(title)
    axis.legend(loc="best")
    figure.tight_layout()
    save_figure(figure, path)


def _viscosity(mesh: IGrid, speed: Tensor, model: TransportConfig) -> CellField:
    """Molecular viscosity of the current streamwise profile."""
    data = torch.zeros(mesh.num_cells, 3, dtype=mesh.dtype)
    data[:, 0] = speed
    zero = torch.zeros(3, dtype=mesh.dtype)
    patches: dict[PatchName, DirichletBC | EmptyBC] = {
        DomainBoundaryPatch.Y_MINUS: DirichletBC(zero),
        DomainBoundaryPatch.Y_PLUS: DirichletBC(zero),
    }
    for name in EMPTY:
        patches[name] = EmptyBC()
    velocity = correct_boundary(
        CellField(
            mesh, data, dimension=dimVelocity, name=VELOCITY
        ).with_boundary_conditions(patches)
    )
    nu = kinematic_viscosity(model, velocity)
    return correct_boundary(nu.with_boundary_conditions(_scalar_walls(True)))


def _momentum(
    mesh: IGrid,
    viscosity: CellField,
    scheme: LaplacianScheme,
    solver: KrylovSolverConfig,
    label: str,
) -> Tensor:
    """One linear solve with the viscosity frozen."""
    unknown = correct_boundary(
        CellField.zeros(
            mesh,
            dimVelocity,
            name=FieldName("u"),
            boundary_conditions=_scalar_walls(False),
        )
    )
    matrix = laplacian(viscosity, unknown, scheme)
    matrix = matrix.add_source(-GRADIENT * mesh.cell_volumes)
    values, performance = solve(matrix, solver)
    if not performance.converged:
        raise RuntimeError(f"{label} momentum did not converge")
    return values


def _scalar_walls(gradient: bool) -> dict[PatchName, _ScalarBC]:
    """Walls are zero-gradient for ``nu`` and no-slip for ``u``."""
    wall: ZeroGradientBC | DirichletBC
    wall = ZeroGradientBC() if gradient else DirichletBC(torch.zeros(()))
    patches: dict[PatchName, _ScalarBC] = {
        DomainBoundaryPatch.Y_MINUS: wall,
        DomainBoundaryPatch.Y_PLUS: wall,
    }
    for name in EMPTY:
        patches[name] = EmptyBC()
    return patches
