"""Laminar backward-facing step, expansion ratio 2, ``Re_H = 200``.

Step height ``h = 1``, inlet channel height ``h`` and downstream channel
height ``H = 2h``.  The inlet is a parabola of mean speed 1 and
``nu = 0.01``.  The literature on this geometry (Armaly et al. 1983,
Erturk 2008) defines the Reynolds number with the mean inlet speed and
``H``, equal to the inlet hydraulic diameter ``2h``, so ``Re_H = 200``
(``Re_h = 100``).  At that Reynolds number the lower-wall reattachment
lies at ``x_r/h = 4.95`` (Katsoudas et al. 2025, Table 1).  The
reattachment point is where the streamwise velocity in the floor cells
turns positive behind the step; it must lie within 10 % of the
reference.

Run from the repository root:

    uv run python -m validations.flow.backward_step.run
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import Tensor
from validations._common import floor_profile, reattachment
from verifications._common import save_figure, set_velocity_patches

from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.runner import Runner, Simulation, StepResult

_STEP = 2.0
_HEIGHT = 1.0
_SPACING = 2.0 / 32.0
_REFERENCE = 4.95
_BAND = (0.9 * _REFERENCE, 1.1 * _REFERENCE)
_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "reattachment.png"


def main() -> None:
    """Run the step, plot the floor velocity and check ``x_r``."""
    state = _run()
    x_coord, speed = floor_profile(
        state.velocity.grid,
        state.velocity.data,
        step=_STEP,
        height=_HEIGHT,
        row=_SPACING,
    )
    length = reattachment(x_coord, speed)
    shown = float("nan") if length is None else length
    print(
        f"steps {state.index}, converged {state.converged}, x_r/h = {shown:.2f}"
    )
    _plot(x_coord, speed, length)
    print(_PLOT)
    if not state.converged:
        raise SystemExit("backward step did not reach the residual control")
    if length is None or not _BAND[0] <= length <= _BAND[1]:
        raise SystemExit("reattachment is outside the expected range")


def _run() -> StepResult:
    """Steady step with a parabolic inlet on the open upstream boundary."""
    return Runner.from_config(_CASE).run(before_step=_set_inlet)


def _set_inlet(case: Simulation, index: int, time: float) -> None:
    """Set the inlet on the simulation grid before the first solve."""
    if index == 1:
        inlet = _inlet(case.mesh.grid)
        set_velocity_patches(case, {DomainBoundaryPatch.X_MINUS: inlet})


def _inlet(mesh: IGrid) -> Tensor:
    """``u = 6 y' (1 - y')`` on the inlet channel ``y in [1, 2]``."""
    patch = mesh.patches[DomainBoundaryPatch.X_MINUS][0]
    y_coord = patch.face_centers(mesh.cell_centers)[:, 1]
    height = (y_coord - _HEIGHT).clamp(0.0, _HEIGHT)
    speed = 6.0 * height * (1.0 - height)
    value = torch.zeros((patch.num_faces, 3), dtype=mesh.dtype)
    value[:, 0] = torch.where(y_coord > _HEIGHT, speed, torch.zeros_like(speed))
    return value


def _plot(x_coord: Tensor, speed: Tensor, length: float | None) -> None:
    """Floor velocity, the reference and the computed reattachment."""
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.axhline(0.0, color="0.5", linewidth=0.8)
    axis.axvspan(
        _BAND[0], _BAND[1], color="0.92", label="acceptance band (+-10 %)"
    )
    axis.axvline(
        _REFERENCE,
        color="black",
        linestyle="--",
        label=f"literature x_r/h = {_REFERENCE:.2f}",
    )
    axis.plot(x_coord.numpy(), speed.numpy(), color="C0", label="gridfoam")
    if length is not None:
        axis.axvline(
            length,
            color="C0",
            linestyle=":",
            label=f"gridfoam x_r/h = {length:.2f}",
        )
    axis.set_xlim(0.0, 14.0)
    axis.set_xlabel("x / h behind the step")
    axis.set_ylabel("u / U_mean in the floor cells")
    axis.set_title("Laminar backward-facing step, Re_H = 200 (Re_h = 100)")
    axis.legend(loc="lower right")
    figure.tight_layout()
    save_figure(figure, _PLOT)


if __name__ == "__main__":
    main()
