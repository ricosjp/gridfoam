"""Converged SIMPLE solutions against the relaxation factors.

Under-relaxation only changes the path to a steady state; a sound
pressure-velocity coupling must reach the same discrete solution for any
factors.  Kovasznay's exact solution at ``Re = 40`` (the case in
``verifications/analytical/kovasznay``) is converged far below the
discretisation error with:

* ``SIMPLE``, ``U 0.7, p 0.3`` (reference);
* ``SIMPLE``, ``U 0.7, p 0.6``: pressure relaxation only;
* ``SIMPLEC``, ``U 0.7, p 1``: the consistent variant;
* ``SIMPLE``, ``U 0.9, p 0.1``: momentum relaxation.

The pressure factor and the SIMPLEC variant must not move the solution
beyond the solver tolerance.  The momentum factor enters the Rhie-Chow
face flux through ``rAU = alpha / A`` exactly as in OpenFOAM, so it does
move the solution, by a term of higher order in the mesh spacing; that
difference must be far below the discretisation error and fall faster
than it.

Run from the repository root:

    uv run python verifications/consistency/relaxation/run.py
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.ticker import NullFormatter
from torch import Tensor

from gridfoam.boundary.conditions.basic import DirichletBC
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.meta.field_names import PHI, VELOCITY
from gridfoam.runner import Runner, RunState, Simulation
from gridfoam.runner.fields import initialise_flow

_RE = 40.0
_LAMBDA = _RE / 2.0 - math.sqrt((_RE / 2.0) ** 2 + 4.0 * math.pi**2)
_HERE = Path(__file__).resolve().parent
_CASE = _HERE.parents[1] / "analytical" / "kovasznay" / "case.yaml"
_PLOT = _HERE / "plots" / "relaxation.png"
_MESHES = ((12, 16), (24, 32), (48, 64))
_WALLS = (
    DomainBoundaryPatch.X_MINUS,
    DomainBoundaryPatch.X_PLUS,
    DomainBoundaryPatch.Y_MINUS,
    DomainBoundaryPatch.Y_PLUS,
)


@dataclass(frozen=True)
class Variant:
    """One relaxation setting."""

    label: str
    consistent: bool
    momentum: float
    pressure: float


_REFERENCE = Variant("SIMPLE U 0.7 p 0.3", False, 0.7, 0.3)
_SAME = (
    Variant("SIMPLE U 0.7 p 0.6", False, 0.7, 0.6),
    Variant("SIMPLEC U 0.7 p 1", True, 0.7, 1.0),
)
_MOMENTUM = Variant("SIMPLE U 0.9 p 0.1", False, 0.9, 0.1)
# Converged to residuals near 1e-11, so the same discrete solution agrees
# to about 1e-11; observed shifts of the momentum factor are 6-8 % of the
# discretisation error.
_SAME_TOL = 1e-9
_SHIFT_RATIO = 0.15


def main() -> None:
    """Converge every variant and compare the solutions."""
    failed: list[str] = []
    rows = []
    for nx, ny in _MESHES:
        reference = _run(_REFERENCE, nx, ny)
        exact = _exact(reference)
        discretisation = _l2(reference.velocity.data - exact)
        moved = _l2(
            _run(_MOMENTUM, nx, ny).velocity.data - reference.velocity.data
        )
        same = [
            _max(_run(variant, nx, ny).velocity.data - reference.velocity.data)
            for variant in _SAME
        ]
        rows.append((1.5 / nx, discretisation, moved, same))
        print(
            f"{nx}x{ny}: |U - exact| {discretisation:.3e}  "
            f"momentum factor moves {moved:.3e}  "
            + "  ".join(
                f"{variant.label}: {value:.1e}"
                for variant, value in zip(_SAME, same, strict=True)
            )
        )
    spacing = np.array([row[0] for row in rows])
    order_error = _slope(spacing, [row[1] for row in rows])
    order_moved = _slope(spacing, [row[2] for row in rows])
    print(
        f"orders: discretisation {order_error:.2f}, "
        f"momentum-factor shift {order_moved:.2f}"
    )
    for spacing_h, error, moved, same in rows:
        if max(same) > _SAME_TOL:
            failed.append(f"pressure factor or SIMPLEC moved {max(same):.1e}")
        if moved > _SHIFT_RATIO * error:
            failed.append(
                f"momentum factor moved {moved / error:.0%} of the "
                f"discretisation error at h = {spacing_h:.3f}"
            )
    if order_moved < order_error - 0.2:
        failed.append(
            f"momentum-factor shift order {order_moved:.2f} below the "
            f"discretisation order {order_error:.2f}"
        )
    _plot(rows)
    print(_PLOT)
    if failed:
        raise SystemExit("relaxation check failed: " + "; ".join(failed))


def _run(variant: Variant, nx: int, ny: int) -> RunState:
    """Converge Kovasznay flow with ``variant`` on ``nx`` x ``ny``."""
    data = copy.deepcopy(yaml.safe_load(_CASE.read_text()))
    data["fluxel"]["root_resolution"] = [nx, ny, 1]
    simulator = data["simulator"]
    simulator["control"]["endTime"] = 100000
    output = simulator["control"]["output"]
    slug = variant.label.replace(" ", "_").replace(".", "")
    output["output_dir"] = str(_HERE / "outputs" / f"{slug}_{nx}x{ny}")
    solution = simulator["fvSolution"]
    for name in ("p", "U"):
        solution["solvers"][name].update({"tolerance": 1e-14, "relTol": 0.01})
    solution["SIMPLE"]["consistent"] = variant.consistent
    solution["SIMPLE"]["residualControl"] = {"p": 1e-11, "U": 1e-12}
    solution["relaxationFactors"] = {
        "fields": {"p": variant.pressure},
        "equations": {"U": variant.momentum},
    }
    config = GridfoamConfig.model_validate(data)
    state = Runner(config).run(before_step=_set_walls)
    if not state.converged:
        raise RuntimeError(f"{variant.label} {nx}x{ny} did not converge")
    return state


def _set_walls(case: Simulation, index: int, time: float) -> None:
    """Exact velocity on every boundary, installed before the first step."""
    if index != 1:
        return
    velocity = case.fields[VELOCITY]
    assert velocity.boundary is not None
    patches = dict(velocity.boundary.patches)
    grid = case.mesh.grid
    for patch in _WALLS:
        block = grid.patches[patch][0]
        center = grid.cell_centers[block.adj_cells] + block.d_vec
        patches[patch] = DirichletBC(_velocity(center))
    case.fields[VELOCITY] = velocity.with_boundary_conditions(patches)
    case.fluxes[PHI] = initialise_flow(case.fields, case.pressure_name)


def _velocity(points: Tensor) -> Tensor:
    """Kovasznay velocity at ``points``."""
    x_coord, y_coord = points[:, 0], points[:, 1]
    wave = torch.exp(_LAMBDA * x_coord)
    value = torch.zeros(points.shape[0], 3, dtype=points.dtype)
    value[:, 0] = 1.0 - wave * torch.cos(2.0 * math.pi * y_coord)
    value[:, 1] = (
        _LAMBDA / (2.0 * math.pi) * wave * torch.sin(2.0 * math.pi * y_coord)
    )
    return value


def _exact(state: RunState) -> Tensor:
    """Exact velocity at the cell centres."""
    grid: IGrid = state.velocity.grid
    return _velocity(grid.cell_centers)


def _l2(difference: Tensor) -> float:
    """Root-mean-square velocity magnitude of ``difference``."""
    return float(torch.sqrt((difference**2).sum(dim=1).mean()))


def _max(difference: Tensor) -> float:
    """Largest velocity component of ``difference``."""
    return float(difference.abs().max())


def _slope(spacing: np.ndarray, values: list[float]) -> float:
    """Least-squares slope of ``log(value)`` against ``log(h)``."""
    return float(np.polyfit(np.log(spacing), np.log(values), 1)[0])


def _describe(variant: Variant) -> str:
    """``SIMPLEC, U factor 0.7, p factor 1`` for the legend."""
    return variant.label.replace(" U ", ", U factor ").replace(
        " p ", ", p factor "
    )


def _plot(rows: list[tuple[float, float, float, list[float]]]) -> None:
    """Discretisation error and relaxation-induced differences against h."""
    spacing = np.array([row[0] for row in rows])
    figure, axis = plt.subplots(figsize=(10.0, 4.5))
    axis.loglog(
        spacing,
        [row[1] for row in rows],
        marker="o",
        label="discretisation error |U - U_exact| (RMS)",
    )
    axis.loglog(
        spacing,
        [row[2] for row in rows],
        marker="s",
        label=f"{_describe(_MOMENTUM)}: change (RMS)",
    )
    for index, variant in enumerate(_SAME):
        axis.loglog(
            spacing,
            [max(row[3][index], 1e-16) for row in rows],
            marker="^",
            linestyle="--",
            label=f"{_describe(variant)}: change (max)",
        )
    top = rows[0][1]
    for order, style in ((2, ":"), (4, "-.")):
        axis.loglog(
            spacing,
            top * (spacing / spacing[0]) ** order,
            color="grey",
            linestyle=style,
            linewidth=1.0,
            label=f"slope {order}",
        )
    axis.set_xlabel("cell size h")
    axis.set_ylabel("velocity difference")
    axis.set_title(
        "Kovasznay flow, Re = 40: change from the reference "
        f"({_describe(_REFERENCE)})",
        fontsize="medium",
    )
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.legend(fontsize="small", loc="center left", bbox_to_anchor=(1.02, 0.5))
    axis.grid(True, which="both", alpha=0.3)
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
