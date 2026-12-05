"""Convection schemes: observed order, boundedness and conservation.

``dq/dt + d(q)/dx = 0`` with unit velocity on ``x in [0, 1]``, ``q = 0``
at the inlet and zero gradient at the outlet.  ``backward`` time
integration at Courant number ``0.25`` with three outer corrections per
step makes the explicit (deferred) part of each scheme implicit.

Two profiles are advected a distance of ``0.3``:

* a smooth ``cos^4`` pulse, refined over three meshes, for the observed
  order of the L1 error against the translated profile;
* a square wave on 200 cells, for the minimum, maximum and total amount.

Run from the repository root:

    uv run python verifications/schemes/advection/run.py
"""

from __future__ import annotations

import math
from collections.abc import Callable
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
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.operators.ddt import ddt
from gridfoam.fv.operators.div import implicit_div
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import KrylovSolverConfig, PatchName
from gridfoam.meta.enums import (
    DdtScheme,
    DivScheme,
    DomainBoundaryPatch,
    PreconditionerType,
    SolverType,
)
from gridfoam.meta.field_names import FieldName
from gridfoam.utils.dimensions import dimless, dimVolumetricFlux

Profile = Callable[[Tensor], Tensor]

_DISTANCE = 0.3
_COURANT = 0.25
_OUTER = 3
_MESHES = (50, 100, 200)
_SQUARE_CELLS = 200
_EMPTY = (
    DomainBoundaryPatch.Y_MINUS,
    DomainBoundaryPatch.Y_PLUS,
    DomainBoundaryPatch.Z_MINUS,
    DomainBoundaryPatch.Z_PLUS,
)
# Scheme, smallest accepted order on the finest pair, must stay bounded.
# Upwind is still pre-asymptotic on these meshes; its limit is 1.
_SCHEMES = (
    (DivScheme.GAUSS_UPWIND, 0.5, True),
    (DivScheme.GAUSS_LIMITED_LINEAR, 1.3, True),
    (DivScheme.GAUSS_VAN_LEER, 1.3, True),
    (DivScheme.GAUSS_LINEAR_UPWIND, 1.8, False),
    (DivScheme.GAUSS_LINEAR, 1.8, False),
)
_BOUND_TOL = 1e-10
_MASS_TOL = 1e-8
_SOLVER = KrylovSolverConfig(
    solver=SolverType.PBICG_STAB,
    preconditioner=PreconditionerType.DILU,
    tolerance=1e-13,
    relTol=0.0,
    maxIter=500,
)
_HERE = Path(__file__).resolve().parent
_ORDER_PLOT = _HERE / "plots" / "order.png"
_SQUARE_PLOT = _HERE / "plots" / "square.png"


def main() -> None:
    """Run the refinement study and the square-wave check."""
    errors: dict[DivScheme, list[float]] = {}
    squares: dict[DivScheme, tuple[Tensor, Tensor]] = {}
    failed = []
    for scheme, minimum, bounded in _SCHEMES:
        errors[scheme] = []
        for cells in _MESHES:
            _, values, exact, _ = _advect(cells, scheme, _smooth)
            errors[scheme].append(float((values - exact).abs().mean()))
        order = math.log2(errors[scheme][-2] / errors[scheme][-1])
        x_coord, values, _, extrema = _advect(_SQUARE_CELLS, scheme, _square)
        squares[scheme] = (x_coord, values)
        low, high, mass = extrema
        print(
            f"{scheme.value:>20}: L1 "
            + " ".join(f"{error:.3e}" for error in errors[scheme])
            + f"  order {order:.2f}  square min {low:+.2e} "
            f"max-1 {high - 1.0:+.2e}  mass {mass:+.2e}"
        )
        if order < minimum:
            failed.append(f"{scheme.value} order {order:.2f} < {minimum}")
        if abs(mass) > _MASS_TOL:
            failed.append(f"{scheme.value} lost mass {mass:.2e}")
        overshoot = max(-low, high - 1.0)
        if bounded and overshoot > _BOUND_TOL:
            failed.append(f"{scheme.value} left [0, 1] by {overshoot:.2e}")
        if not bounded and overshoot < 1e-3:
            # The square wave must expose unbounded schemes; otherwise
            # the boundedness check above would prove nothing.
            failed.append(f"{scheme.value} unexpectedly stayed bounded")
    if failed:
        raise SystemExit("advection check failed: " + "; ".join(failed))
    _plot_order(errors)
    _plot_square(squares)
    print(_ORDER_PLOT)
    print(_SQUARE_PLOT)


def _smooth(x_coord: Tensor) -> Tensor:
    """``cos^4`` pulse of half-width ``0.15`` centred at ``x = 0.3``."""
    r = (x_coord - 0.3) / 0.15
    pulse = torch.cos(0.5 * math.pi * r) ** 4
    return torch.where(r.abs() < 1.0, pulse, torch.zeros_like(r))


def _square(x_coord: Tensor) -> Tensor:
    """Unit square wave on ``[0.15, 0.45)``."""
    return ((x_coord >= 0.15) & (x_coord < 0.45)).to(x_coord.dtype)


def _mesh(cells: int) -> IGrid:
    """Uniform rod; the transverse patches are empty."""
    domain = fluxel.BoundingBox((0.0, 0.0, 0.0), (1.0, 0.1, 0.1))
    manager = fluxel.FluxelManager(domain, (cells, 1, 1), 0)
    built = manager.build_axis_projected_mesh(
        mesh_path=None, target_level=0, refinement_regions=[]
    )
    mesh = AxisProjectedGrid.create(
        built, dtype=torch.float64, device=torch.device("cpu")
    )
    return mesh.with_empty_patches(_EMPTY)


def _unit_flux(grid: IGrid) -> FaceField:
    """Face flux of the velocity ``(1, 0, 0)``."""
    phi = FaceField.zeros(grid, dimVolumetricFlux).with_single(
        grid.internal.Sf_s[:, 0]
    )
    for kind, side in grid.boundary_keys:
        phi = phi.with_boundary_side(
            kind, side, grid.boundary_Sf(kind, side)[:, 0]
        )
    return phi


def _advect(
    cells: int, scheme: DivScheme, profile: Profile
) -> tuple[Tensor, Tensor, Tensor, tuple[float, float, float]]:
    """Advect ``profile`` by ``_DISTANCE``.

    Returns
    -------
    tuple
        Sorted cell centres, final values, translated exact profile, and
        ``(minimum, maximum, relative change of the total amount)`` over
        every step.
    """
    grid = _mesh(cells)
    x_coord = grid.cell_centers[:, 0]
    patches: dict[PatchName, DirichletBC | ZeroGradientBC | EmptyBC] = {
        DomainBoundaryPatch.X_MINUS: DirichletBC(
            torch.zeros((), dtype=grid.dtype)
        ),
        DomainBoundaryPatch.X_PLUS: ZeroGradientBC(),
        **{patch: EmptyBC() for patch in _EMPTY},
    }
    field = correct_boundary(
        CellField(
            grid, profile(x_coord), dimension=dimless, name=FieldName("q")
        ).with_boundary_conditions(patches)
    )
    phi = _unit_flux(grid)
    steps = int(round(_DISTANCE * cells / _COURANT))
    dt = _DISTANCE / steps
    volume = grid.cell_volumes
    initial = float((field.data * volume).sum())
    low, high = float(field.data.min()), float(field.data.max())
    for step in range(steps):
        field = field.store_old_time(dt, levels=2)
        for _ in range(_OUTER):
            matrix = ddt(field, dt, DdtScheme.BACKWARD) + implicit_div(
                phi, field, scheme
            )
            data, performance = solve(matrix, _SOLVER, psi=field.data)
            if not performance.converged:
                raise RuntimeError(f"{scheme.value} diverged at step {step}")
            field = correct_boundary(field.with_data(data))
        low = min(low, float(field.data.min()))
        high = max(high, float(field.data.max()))
    mass = float((field.data * volume).sum()) / initial - 1.0
    order = torch.argsort(x_coord)
    exact = profile(x_coord - _DISTANCE)
    return (
        x_coord[order],
        field.data[order],
        exact[order],
        (low, high, mass),
    )


def _plot_order(errors: dict[DivScheme, list[float]]) -> None:
    """L1 error against cell size, with slope-1 and slope-2 guides."""
    sizes = torch.tensor([1.0 / cells for cells in _MESHES]).numpy()
    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    for scheme, values in errors.items():
        axis.loglog(sizes, values, marker="o", label=scheme.value)
    top = max(values[0] for values in errors.values())
    for order, style in ((1, "--"), (2, ":")):
        axis.loglog(
            sizes,
            top * 1.3 * (sizes / sizes[0]) ** order,
            color="grey",
            linestyle=style,
            linewidth=1.0,
            label=f"slope {order}",
        )
    axis.set_xlabel("cell size h")
    axis.set_ylabel("mean |q - q_exact|")
    axis.set_title("Smooth pulse after a translation of 0.3")
    axis.legend(loc="best", fontsize="small")
    axis.grid(True, which="both", alpha=0.3)
    figure.tight_layout()
    _ORDER_PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_ORDER_PLOT, dpi=120)
    plt.close(figure)


def _plot_square(squares: dict[DivScheme, tuple[Tensor, Tensor]]) -> None:
    """Square wave after the translation, one curve per scheme."""
    x_line = torch.linspace(0.0, 1.0, 1001, dtype=torch.float64)
    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    axis.plot(
        x_line.numpy(),
        _square(x_line - _DISTANCE).numpy(),
        color="black",
        linewidth=1.5,
        label="exact",
    )
    for scheme, (x_coord, values) in squares.items():
        axis.plot(x_coord.numpy(), values.numpy(), label=scheme.value)
    axis.set_xlim(0.3, 0.9)
    axis.set_xlabel("x")
    axis.set_ylabel("q")
    axis.set_title(f"Square wave on {_SQUARE_CELLS} cells")
    axis.legend(loc="upper right", fontsize="small")
    figure.tight_layout()
    _SQUARE_PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_SQUARE_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
