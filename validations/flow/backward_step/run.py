"""Laminar backward-facing step, expansion ratio 2, Re_h = 100.

The inlet is a parabola of mean speed 1 on a channel of height 1.
``nu = 0.01``, so ``Re_h = U_mean h / nu = 100``.  The step occupies
``x <= 2``.  Erturk (2008) gives a reattachment near ``2.9`` step
heights for this laminar expansion.  The figure is the streamwise
velocity in the cells on the downstream floor.

Run from the repository root:

    uv run python validations/flow/backward_step/run.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import Tensor

from gridfoam.boundary.conditions.basic import DirichletBC
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.runner import Runner, RunState, Simulation
from gridfoam.runner.fields import initialise_flow

_STEP = 2.0
_HEIGHT = 1.0
_REFERENCE = 2.9
_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "reattachment.png"


def main() -> None:
    """Run the step and write the floor velocity."""
    state = _run()
    x_coord, speed = _floor(state)
    station = _reattachment(x_coord, speed)
    length = float("nan")
    if station is not None:
        length = (station - _STEP) / _HEIGHT
    print(
        f"steps {state.index}, converged {state.converged}, "
        f"x_r/h = {length:.2f}"
    )
    _plot(x_coord, speed, station)
    print(_PLOT)
    if station is None or not 1.5 <= length <= 6.0:
        raise SystemExit("reattachment is outside the laminar range")


def _run() -> RunState:
    """Steady step with a parabolic inlet on the open upstream boundary."""
    return Runner.from_config(_CASE).run(before_step=_set_inlet)


def _set_inlet(case: Simulation, index: int, time: float) -> None:
    """Set the inlet on the simulation grid before the first solve."""
    if index != 1:
        return
    velocity = case.fields["U"]
    assert velocity.boundary is not None
    patches = dict(velocity.boundary.patches)
    patches[DomainBoundaryPatch.X_MINUS] = DirichletBC(_inlet(case.mesh.grid))
    case.fields["U"] = velocity.with_boundary_conditions(patches)
    case.fluxes["phi"] = initialise_flow(case.fields, case.pressure_name)


def _inlet(mesh: IGrid) -> Tensor:
    """``u = 6 y' (1 - y')`` on the inlet channel ``y in [1, 2]``."""
    blocks = mesh.patches[DomainBoundaryPatch.X_MINUS]
    patch = blocks[0]
    y_coord = mesh.cell_centers[patch.adj_cells, 1] + patch.d_vec[:, 1]
    height = (y_coord - _HEIGHT).clamp(0.0, _HEIGHT)
    speed = 6.0 * height * (1.0 - height)
    value = torch.zeros((patch.num_faces, 3), dtype=mesh.dtype)
    value[:, 0] = torch.where(y_coord > _HEIGHT, speed, torch.zeros_like(speed))
    return value


def _floor(state: RunState) -> tuple[Tensor, Tensor]:
    """Lowest cell in each column downstream of the step."""
    velocity = state.velocity
    centers = velocity.grid.cell_centers
    dx = 16.0 / 80.0
    dy = 2.0 / 32.0
    index = torch.round(centers[:, 0] / dx - 0.5).to(torch.long)
    downstream = centers[:, 0] > _STEP + dx
    chosen_x: list[float] = []
    chosen_u: list[float] = []
    for column in torch.unique(index[downstream]).tolist():
        mask = downstream & (index == column)
        local = torch.where(mask)[0]
        nearest = local[torch.argmin(centers[local, 1])]
        if float(centers[nearest, 1]) > 2.0 * dy:
            continue
        chosen_x.append(float(centers[nearest, 0]))
        chosen_u.append(float(velocity.data[nearest, 0]))
    order = sorted(range(len(chosen_x)), key=chosen_x.__getitem__)
    x_coord = torch.tensor([chosen_x[i] for i in order], dtype=torch.float64)
    speed = torch.tensor([chosen_u[i] for i in order], dtype=torch.float64)
    return x_coord, speed


def _reattachment(x_coord: Tensor, speed: Tensor) -> float | None:
    """First return to positive ``u`` after a negative sample."""
    negative = False
    for place, value in zip(x_coord.tolist(), speed.tolist(), strict=True):
        if value < 0.0:
            negative = True
        elif negative and value >= 0.0:
            return float(place)
    return None


def _plot(x_coord: Tensor, speed: Tensor, station: float | None) -> None:
    """Floor velocity and the reference reattachment station."""
    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    axis.axhline(0.0, color="0.5", linewidth=0.8)
    axis.plot(x_coord.numpy(), speed.numpy(), marker="o", label="floor u")
    axis.axvline(
        _STEP + _REFERENCE * _HEIGHT,
        color="black",
        linestyle="--",
        label="Erturk x_r/h = 2.9",
    )
    if station is not None:
        axis.axvline(station, color="C1", linestyle=":", label="numerical")
    axis.set_xlabel("x")
    axis.set_ylabel("u")
    axis.set_title("Backward-facing step, Re_h = 100")
    axis.legend(loc="best")
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
