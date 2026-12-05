"""Cross-power-law plane Poiseuille flow.

The viscosity is OpenFOAM's ``nonNewtonianIcoFoam/offsetCylinder`` model,

``nu = (nu0 - nuInf) / (1 + (m |strain|)^n) + nuInf``

with that tutorial's coefficients.  Stress in a channel is linear, so the
exact speed follows by integrating the inverted constitutive law.  The
cylinder tutorial itself has no analytical profile.

Run from the repository root:

    uv run python verifications/analytical/cross_power_law/run.py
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
    CrossPowerLawTransportConfig,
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
_NU0 = 0.01
_NU_INF = 10.0
_M = 0.4
_EXPONENT = 3.0
_HALF = 0.5
_ITERS = 120
_RELAX = 0.4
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
    """Iterate the lagged viscosity and write the profile."""
    y_coord, velocity = _solve()
    exact = _exact(y_coord)
    error = float((velocity - exact).abs().max())
    print(f"max |u - Cross| = {error:.3e}")
    _plot(y_coord, velocity, exact)
    print(_PLOT)
    # Observed 4e-3; constant nu or a sqrt(2) strain-rate error exceeds 0.08.
    if error > 1e-2:
        raise SystemExit("Cross profile left the integrated channel")


def _exact(y_coord: Tensor) -> Tensor:
    """Integrate ``du/dy = sign * rate(|G (1/2 - y)|)`` from the wall."""
    y_line = torch.linspace(0.0, 1.0, 801, dtype=y_coord.dtype)
    stress = _G * torch.abs(_HALF - y_line)
    rate = _rate(stress)
    sign = torch.where(y_line < _HALF, 1.0, -1.0)
    gradient = sign * rate
    step = y_line[1] - y_line[0]
    increment = 0.5 * (gradient[:-1] + gradient[1:]) * step
    speed = torch.zeros_like(y_line)
    speed[1:] = torch.cumsum(increment, dim=0)
    return _sample(y_line, speed, y_coord)


def _rate(stress: Tensor) -> Tensor:
    """Invert ``nu(rate) * rate = stress`` by bisection.

    Newton overshoots because ``nu`` jumps by orders of magnitude.
    """
    upper = torch.clamp(stress / min(_NU0, _NU_INF), min=0.0)
    lower = torch.zeros_like(stress)
    rate = upper
    for _ in range(50):
        rate = 0.5 * (lower + upper)
        group = 1.0 + torch.pow(_M * rate, _EXPONENT)
        nu = (_NU0 - _NU_INF) / group + _NU_INF
        too_high = nu * rate > stress
        upper = torch.where(too_high, rate, upper)
        lower = torch.where(too_high, lower, rate)
    return rate


def _sample(y_line: Tensor, speed: Tensor, y_coord: Tensor) -> Tensor:
    """Linear sample of a wall-to-wall profile."""
    index = torch.searchsorted(y_line, y_coord).clamp(1, y_line.numel() - 1)
    left = index - 1
    span = y_line[index] - y_line[left]
    weight = (y_coord - y_line[left]) / span
    return speed[left] + weight * (speed[index] - speed[left])


def _solve() -> tuple[Tensor, Tensor]:
    """Fixed point of ``laplacian(nu(u), u) = -G``."""
    mesh = _mesh()
    model = CrossPowerLawTransportConfig(
        type=TransportModelType.CROSS_POWER_LAW,
        nu0=_NU0,
        nuInf=_NU_INF,
        m=_M,
        n=_EXPONENT,
    )
    speed = torch.zeros(mesh.num_cells, dtype=mesh.dtype)
    for _ in range(_ITERS):
        viscosity = _viscosity(mesh, speed, model)
        updated = _momentum(mesh, viscosity)
        speed = (1.0 - _RELAX) * speed + _RELAX * updated
    order = torch.argsort(mesh.cell_centers[:, 1])
    return mesh.cell_centers[order, 1], speed[order]


def _viscosity(
    mesh: IGrid, speed: Tensor, model: CrossPowerLawTransportConfig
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
        raise RuntimeError("Cross momentum did not converge")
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
        tolerance=1e-12,
        relTol=0.0,
        maxIter=400,
    )


def _plot(y_coord: Tensor, velocity: Tensor, exact: Tensor) -> None:
    """Integrated Cross profile with the cell values on top."""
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
    axis.set_title("Cross-power-law Poiseuille")
    axis.legend(loc="best")
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
