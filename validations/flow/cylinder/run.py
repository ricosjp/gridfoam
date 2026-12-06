"""Steady flow past a circular cylinder at ``Re = 20`` and ``Re = 40``.

A cylinder of diameter ``D = 1`` in a uniform stream ``U = 1`` on a
``45 D x 30 D`` slab, with ``nu = 1/Re``.  Each Reynolds number is solved
on three meshes whose wall spacing is ``D/8``, ``D/16`` and ``D/32``.
The drag coefficient ``Cd`` and the length ``L/D`` of the closed wake,
from the rear of the cylinder to the point on the centreline where the
streamwise velocity turns positive, are compared on the finest mesh with
the spread of the literature:

* Dennis & Chang (1970), J. Fluid Mech. 42, 471,
  https://doi.org/10.1017/S0022112070001428: ``Cd = 2.045 / 1.522`` and
  ``L/D = 0.94 / 2.35`` at ``Re = 20 / 40``.
* Fornberg (1980), J. Fluid Mech. 98, 819,
  https://doi.org/10.1017/S0022112080000419: ``Cd = 2.00 / 1.50``.
* Coutanceau & Bouard (1977), J. Fluid Mech. 79, 231,
  https://doi.org/10.1017/S0022112077000135 (experiment):
  ``L/D = 0.93 / 2.13``.

How the circle cuts the cells changes from level to level, so the
coarse meshes do not converge at a steady rate and are not
extrapolated; a ``D/64`` run is reported on the documentation page.
The side walls at ``+-15 D`` block 3.3 % of the slab, which raises the
drag by a few per cent.

The axis-projected grid also solves the inside of the cylinder.  The
force integration adds both sides of the surface; the inside holds no
flow and a nearly uniform pressure, so its share of the drag must be
negligible.  That share is reported separately.

Run from the repository root:

    uv run python validations/flow/cylinder/run.py
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch import Tensor

from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.fv.operators.grad import grad
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.enums import GradScheme
from gridfoam.meta.field_names import NU_EFF
from gridfoam.post.forces.integration import integrate_forces
from gridfoam.runner import Runner, RunState

_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "convergence.png"
_LEVELS = (3, 4, 5)
_RADIUS = 0.5
_DEPTH = 1.0
# Reynolds number -> (reference Cd, reference L/D, accepted Cd, accepted L/D)
_REFERENCE = {
    20: (2.045, 0.94, (1.95, 2.15), (0.85, 1.00)),
    40: (1.522, 2.35, (1.45, 1.62), (2.05, 2.40)),
}
# Inside share of the drag, relative to Cd, on the finest mesh.
_INSIDE_SHARE = 0.01


@dataclass(frozen=True)
class Result:
    """One converged run."""

    level: int
    cells: int
    steps: int
    drag: float
    pressure_drag: float
    viscous_drag: float
    inside_drag: float
    wake: float


def main() -> None:
    """Run every Reynolds number on every mesh and check the extrapolation."""
    results: dict[int, list[Result]] = {}
    failed: list[str] = []
    for reynolds, (_, _, cd_band, wake_band) in _REFERENCE.items():
        results[reynolds] = [_run(reynolds, level) for level in _LEVELS]
        for result in results[reynolds]:
            print(
                f"Re {reynolds} D/{2**result.level:<2} cells {result.cells:>6} "
                f"steps {result.steps:>5}  Cd {result.drag:.4f} "
                f"(pressure {result.pressure_drag:.4f}, viscous "
                f"{result.viscous_drag:.4f}, inside {result.inside_drag:+.1e})"
                f"  L/D {result.wake:.3f}"
            )
        finest = results[reynolds][-1]
        print(
            f"Re {reynolds}: finest Cd {finest.drag:.4f} (band {cd_band}), "
            f"L/D {finest.wake:.3f} (band {wake_band})"
        )
        if not cd_band[0] <= finest.drag <= cd_band[1]:
            failed.append(f"Re {reynolds} Cd {finest.drag:.3f}")
        if not wake_band[0] <= finest.wake <= wake_band[1]:
            failed.append(f"Re {reynolds} L/D {finest.wake:.3f}")
        if abs(finest.inside_drag) > _INSIDE_SHARE * finest.drag:
            failed.append(f"Re {reynolds} inside drag {finest.inside_drag:.2e}")
    _plot(results)
    print(_PLOT)
    if failed:
        raise SystemExit("cylinder check failed: " + "; ".join(failed))


def _run(reynolds: int, level: int) -> Result:
    """Converge one Reynolds number on surface level ``level``."""
    data = copy.deepcopy(yaml.safe_load(_CASE.read_text()))
    fluxel = data["fluxel"]
    fluxel["target_level"] = level
    near, far = fluxel["refinement_regions"]
    near["level"] = level - 1
    far["level"] = max(level - 2, 0)
    simulator = data["simulator"]
    simulator["properties"]["transport"]["nu"] = 1.0 / reynolds
    output = simulator["control"]["output"]
    output["output_dir"] = f"{output['output_dir']}/re{reynolds}_level{level}"
    last = Runner.from_config(GridfoamConfig.model_validate(data)).run()
    if not last.converged:
        raise RuntimeError(f"Re {reynolds} level {level} did not converge")
    if last.forces is None:
        raise RuntimeError("the final step carries no forces")
    loads = last.forces.loads
    scale = 0.5 * _DEPTH  # Aref = D x slab thickness with D = 1
    return Result(
        level=level,
        cells=last.velocity.grid.num_cells,
        steps=last.index,
        drag=float(last.forces.coefficients.Cd),
        pressure_drag=float(loads.pressure_force[0]) / scale,
        viscous_drag=float(loads.viscous_force[0]) / scale,
        inside_drag=_inside_drag(last) / scale,
        wake=_wake_length(last),
    )


def _inside_drag(state: RunState) -> float:
    """Drag from the faces whose cell lies inside the cylinder."""
    velocity = state.velocity
    grid = velocity.grid
    radius = torch.hypot(grid.cell_centers[:, 0], grid.cell_centers[:, 1])
    inside = [
        _subset(side, radius[side.adj_cells] < _RADIUS)
        for side in grid.patches["_default"]
    ]
    gradient = grad(velocity, GradScheme.GAUSS_LINEAR)
    loads = integrate_forces(
        [side for side in inside if side.num_faces],
        state.pressure,
        velocity,
        state.fields[NU_EFF],
        gradient,
        rho=1.0,
        center=torch.zeros(3, dtype=grid.dtype),
        surface_integration=True,
    )
    return float(loads.force[0])


def _subset(side: PatchFaces, keep: Tensor) -> PatchFaces:
    """The faces of ``side`` selected by ``keep``."""
    idx = side.idx[keep]
    mask = torch.zeros_like(side.mask)
    mask[idx] = True
    return replace(
        side,
        mask=mask,
        idx=idx,
        adj_cells=side.adj_cells[keep],
        d_vec=side.d_vec[keep],
        mag_d=side.mag_d[keep],
        Sf=side.Sf[keep],
        mag_Sf=side.mag_Sf[keep],
        near_boundary=side.near_boundary[keep],
        anchor_id=side.anchor_id[keep],
        wall_normal=side.wall_normal[keep],
        half_width=side.half_width[keep],
    )


def _wake_length(state: RunState) -> float:
    """``L/D`` from the rear of the cylinder to where ``U_x`` turns positive.

    The centreline ``y = 0`` is a face line.  Behind the cylinder the
    cells whose ``y`` extent touches it, one on each side at every ``x``,
    are averaged.
    """
    grid = state.velocity.grid
    centers = grid.cell_centers
    size = torch.sqrt(grid.cell_volumes / _DEPTH)
    select = (centers[:, 0] > _RADIUS) & (
        centers[:, 1].abs() <= 0.5 * size * 1.0001
    )
    x_coord = centers[select, 0]
    speed = state.velocity.data[select, 0]
    places, inverse = torch.unique(x_coord, return_inverse=True)
    total = torch.zeros_like(places).index_add(0, inverse, speed)
    count = torch.zeros_like(places).index_add(
        0, inverse, torch.ones_like(speed)
    )
    mean = total / count
    reverse = torch.nonzero(mean < 0).flatten()
    if reverse.numel() == 0:
        return 0.0
    last = int(reverse.max())
    if last + 1 >= places.numel():
        return math.inf
    x0, x1 = float(places[last]), float(places[last + 1])
    u0, u1 = float(mean[last]), float(mean[last + 1])
    return x0 + (x1 - x0) * u0 / (u0 - u1) - _RADIUS


def _plot(results: dict[int, list[Result]]) -> None:
    """Cd and L/D against wall spacing with references and limits."""
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.5))
    for reynolds, runs in results.items():
        cd_ref, wake_ref, _, _ = _REFERENCE[reynolds]
        spacing = np.array([1.0 / 2**run.level for run in runs])
        for axis, values, reference, name in (
            (axes[0], [run.drag for run in runs], cd_ref, "Cd"),
            (axes[1], [run.wake for run in runs], wake_ref, "L/D"),
        ):
            (line,) = axis.plot(
                spacing, values, marker="o", label=f"Re {reynolds}"
            )
            axis.axhline(
                reference,
                color=line.get_color(),
                linestyle="--",
                linewidth=1.0,
                label=f"Dennis & Chang, Re {reynolds}",
            )
            axis.set_ylabel(name)
    for axis in axes:
        axis.set_xlabel("wall spacing h / D")
        axis.set_xlim(left=-0.005)
        axis.legend(fontsize="small")
        axis.grid(True, alpha=0.3)
    axes[0].set_title("Drag coefficient")
    axes[1].set_title("Closed-wake length")
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
