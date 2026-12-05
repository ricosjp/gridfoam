"""Convection across 2:1 faces: boundedness, conservation and accuracy.

``dq/dt + d(q)/dx = 0`` with unit velocity on the strip
``[0, 1.5] x [0, 0.25]`` (one cell thick, ``empty`` front and back).  The
box ``[0.375, 0.625] x [0.0625, 0.1875]`` is refined once, so the pulse
crosses 2:1 faces normal to the flow on entering and leaving it, and
runs along 2:1 faces parallel to the flow.  The exact solution does not
vary in ``y``; the rows through the box are resolved more finely than
the others, so the discrete solution does; that spread is reported.

A smooth ``cos^4`` pulse and a square wave start at ``x = 0.15`` and are
advected a distance of 0.6, past the box, with ``backward`` time
integration at Courant number 0.25 on the fine cells and three outer
passes per step.  The same runs on uniform meshes give the reference
error.

Checks: ``upwind`` and ``limitedLinear`` stay in ``[0, 1]``; ``vanLeer``,
whose gradient ratio is extrapolated along a centre-to-centre line that
is not normal to a 2:1 face, stays within 0.5 %; every scheme conserves
the total amount; and the smooth-pulse error on the refined mesh is no
larger than on the uniform mesh and converges at the uniform-mesh order.
On these meshes the schemes are not yet asymptotic (upwind's numerical
diffusion spans the pulse), so the ``y`` spread is reported, not
judged.

Run from the repository root:

    uv run python verifications/schemes/advection_refined/run.py
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import fluxel
import matplotlib.pyplot as plt
import numpy as np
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

_LENGTH = 1.5
_HEIGHT = 0.25
_BOX = ((0.375, 0.0625, 0.0), (0.625, 0.1875, 0.1), 1)
_START, _HALF, _DISTANCE = 0.15, 0.1, 0.6
_COURANT = 0.25
_OUTER = 3
_MESHES = (32, 64, 128)
_SQUARE_CELLS = 64
_EMPTY = (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS)
# Scheme, largest accepted excursion outside [0, 1] (None: unbounded).
_SCHEMES = (
    (DivScheme.GAUSS_UPWIND, 1e-10),
    (DivScheme.GAUSS_LIMITED_LINEAR, 1e-10),
    (DivScheme.GAUSS_VAN_LEER, 5e-3),
    (DivScheme.GAUSS_LINEAR_UPWIND, None),
    (DivScheme.GAUSS_LINEAR, None),
)
_MASS_TOL = 1e-8
# The refined-mesh order may trail the uniform one by this much.
_ORDER_SLACK = 0.3
_SOLVER = KrylovSolverConfig(
    solver=SolverType.PBICG_STAB,
    preconditioner=PreconditionerType.DILU,
    tolerance=1e-13,
    relTol=0.0,
    maxIter=500,
)
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "advection.png"


@dataclass(frozen=True)
class Run:
    """One advected profile."""

    error: float
    low: float
    high: float
    mass: float
    spread: float
    x_coord: Tensor
    values: Tensor


def main() -> None:
    """Run every scheme on uniform and refined meshes and check them."""
    failed: list[str] = []
    errors: dict[tuple[DivScheme, bool], list[float]] = {}
    spreads: dict[DivScheme, list[float]] = {}
    squares: dict[DivScheme, Run] = {}
    for scheme, bound in _SCHEMES:
        errors[scheme, False] = [
            _advect(cells, scheme, _smooth, refined=False).error
            for cells in _MESHES
        ]
        refined_runs = [
            _advect(cells, scheme, _smooth, refined=True) for cells in _MESHES
        ]
        errors[scheme, True] = [run.error for run in refined_runs]
        spreads[scheme] = [run.spread for run in refined_runs]
        square = _advect(_SQUARE_CELLS, scheme, _square, refined=True)
        squares[scheme] = square
        uniform = _order(errors[scheme, False])
        refined_order = _order(errors[scheme, True])
        print(
            f"{scheme.value:>20}: L1 uniform "
            + " ".join(f"{e:.2e}" for e in errors[scheme, False])
            + f" ({uniform:.2f}); refined "
            + " ".join(f"{e:.2e}" for e in errors[scheme, True])
            + f" ({refined_order:.2f}); y-spread "
            + " ".join(f"{v:.1e}" for v in spreads[scheme])
            + f"; square min {square.low:+.1e} "
            f"max-1 {square.high - 1.0:+.1e} mass {square.mass:+.1e}"
        )
        if refined_order < uniform - _ORDER_SLACK:
            failed.append(f"{scheme.value} refined order {refined_order:.2f}")
        if abs(square.mass) > _MASS_TOL:
            failed.append(f"{scheme.value} lost mass {square.mass:.1e}")
        if errors[scheme, True][-1] > errors[scheme, False][-1]:
            failed.append(f"{scheme.value} refined error above uniform")
        overshoot = max(-square.low, square.high - 1.0)
        if bound is not None and overshoot > bound:
            failed.append(f"{scheme.value} left [0, 1] by {overshoot:.1e}")
    _plot(errors, squares)
    print(_PLOT)
    if failed:
        raise SystemExit("refined advection check failed: " + "; ".join(failed))


def _smooth(x_coord: Tensor) -> Tensor:
    """``cos^4`` pulse of half-width ``_HALF`` centred at ``_START``."""
    r = (x_coord - _START) / _HALF
    pulse = torch.cos(0.5 * math.pi * r) ** 4
    return torch.where(r.abs() < 1.0, pulse, torch.zeros_like(r))


def _square(x_coord: Tensor) -> Tensor:
    """Unit square wave of width ``2 _HALF`` centred at ``_START``."""
    return ((x_coord - _START).abs() < _HALF).to(x_coord.dtype)


def _mesh(cells: int, refined: bool) -> IGrid:
    """Strip of ``cells`` root cells along ``x``, optionally refined."""
    rows = int(round(cells * _HEIGHT))
    columns = int(round(cells * _LENGTH))
    domain = fluxel.BoundingBox((0.0, 0.0, 0.0), (_LENGTH, _HEIGHT, 0.1))
    manager = fluxel.FluxelManager(domain, (columns, rows, 1), 0)
    built = manager.build_axis_projected_mesh(
        mesh_path=None,
        target_level=1 if refined else 0,
        refinement_regions=[_BOX] if refined else [],
    )
    grid = AxisProjectedGrid.create(
        built, dtype=torch.float64, device=torch.device("cpu")
    )
    return grid.with_empty_patches(_EMPTY)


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
    cells: int, scheme: DivScheme, profile: Profile, *, refined: bool
) -> Run:
    """Advect ``profile`` by ``_DISTANCE`` on one mesh."""
    grid = _mesh(cells, refined)
    centers = grid.cell_centers
    patches: dict[PatchName, DirichletBC | ZeroGradientBC | EmptyBC] = {
        DomainBoundaryPatch.X_MINUS: DirichletBC(
            torch.zeros((), dtype=grid.dtype)
        ),
        DomainBoundaryPatch.X_PLUS: ZeroGradientBC(),
        DomainBoundaryPatch.Y_MINUS: ZeroGradientBC(),
        DomainBoundaryPatch.Y_PLUS: ZeroGradientBC(),
        **{patch: EmptyBC() for patch in _EMPTY},
    }
    field = correct_boundary(
        CellField(
            grid, profile(centers[:, 0]), dimension=dimless, name=FieldName("q")
        ).with_boundary_conditions(patches)
    )
    phi = _unit_flux(grid)
    finest = 1.0 / cells / (2 if refined else 1)
    steps = int(math.ceil(_DISTANCE / (_COURANT * finest)))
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
    exact = profile(centers[:, 0] - _DISTANCE)
    error = float(((field.data - exact).abs() * volume).sum() / volume.sum())
    places, inverse = torch.unique(centers[:, 0], return_inverse=True)
    top = torch.full_like(places, -math.inf).scatter_reduce(
        0, inverse, field.data, reduce="amax"
    )
    bottom = torch.full_like(places, math.inf).scatter_reduce(
        0, inverse, field.data, reduce="amin"
    )
    mean = torch.zeros_like(places).index_add(
        0, inverse, field.data * volume
    ) / torch.zeros_like(places).index_add(0, inverse, volume)
    return Run(
        error=error,
        low=low,
        high=high,
        mass=float((field.data * volume).sum()) / initial - 1.0,
        spread=float((top - bottom).max()),
        x_coord=places,
        values=mean,
    )


def _order(errors: list[float]) -> float:
    """``log2`` ratio of the two finest meshes."""
    return math.log2(errors[-2] / errors[-1])


def _plot(
    errors: dict[tuple[DivScheme, bool], list[float]],
    squares: dict[DivScheme, Run],
) -> None:
    """Smooth-pulse error against h, and the square wave on the refined mesh."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.0, 4.5))
    sizes = np.array([1.0 / cells for cells in _MESHES])
    for scheme, _ in _SCHEMES:
        (line,) = left.loglog(
            sizes, errors[scheme, True], marker="o", label=scheme.value
        )
        left.loglog(
            sizes,
            errors[scheme, False],
            marker=".",
            linestyle=":",
            color=line.get_color(),
        )
    left.set_xlabel("root cell size h")
    left.set_ylabel("mean |q - q_exact|")
    left.set_title("Smooth pulse: refined (solid), uniform (dotted)")
    left.legend(fontsize="x-small")
    left.grid(True, which="both", alpha=0.3)
    x_line = torch.linspace(0.0, _LENGTH, 1501, dtype=torch.float64)
    right.plot(
        x_line.numpy(),
        _square(x_line - _DISTANCE).numpy(),
        color="black",
        label="exact",
    )
    for scheme, run in squares.items():
        right.plot(run.x_coord.numpy(), run.values.numpy(), label=scheme.value)
    right.axvspan(_BOX[0][0], _BOX[1][0], color="grey", alpha=0.15)
    right.set_xlabel("x")
    right.set_ylabel("q")
    right.set_title(f"Square wave, {_SQUARE_CELLS} root cells (box shaded)")
    right.legend(fontsize="x-small", loc="upper left")
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
