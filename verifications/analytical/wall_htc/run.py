"""HTC wall against the exact conduction profile of a Robin boundary.

Cold wall ``T = 0`` at ``y = 0``. The hot wall at ``y = 1`` uses
``externalWallHeatFluxTemperature`` in coefficient mode with
``h = 2000``, ``Ta = 1`` and ``rhoCpRef = 1000``, so the kinematic
coefficient is ``h_k = h / rhoCpRef = 2``. With the conductivity
``kappa = nu/Pr = 1`` the heat balance gives the straight profile
``T = Tw y`` with ``Tw = h_k / (h_k + kappa) = 2/3``. A wrong ``h``, a
wrong conductivity or ``rhoCpRef`` applied the wrong way changes ``Tw``.

Run from the repository root:

    uv run python verifications/analytical/wall_htc/run.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.meta.field_names import TEMPERATURE
from gridfoam.runner import Runner, RunState

_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "profile.png"
_H_KINEMATIC = 2000.0 / 1000.0
_KAPPA = 1.0
_WALL = _H_KINEMATIC / (_H_KINEMATIC + _KAPPA)


def main() -> None:
    """Solve the HTC slab and compare with ``T = Tw y``."""
    state = _run()
    y_coord, temperature = _profile(state.fields[TEMPERATURE])
    error = float((temperature - _WALL * y_coord).abs().max())
    speed = float(state.velocity.data.norm(dim=1).max())
    print(
        f"steps {state.index}, converged {state.converged}, "
        f"max |T - Tw y| = {error:.3e} (Tw = {_WALL:.4f}), "
        f"max |U| = {speed:.3e}"
    )
    _plot(y_coord, temperature)
    print(_PLOT)
    if not state.converged:
        raise SystemExit("wall HTC did not reach the residual control")
    if error > 1.0e-8 or speed > 1.0e-8:
        raise SystemExit("wall HTC left the exact Robin profile")


def _run() -> RunState:
    """Steady SIMPLE. Stop when the residual control is met."""
    last: RunState | None = None
    for state in Runner.from_config(_CASE).iterate():
        last = state
    if last is None:
        raise RuntimeError("wall_htc took no step")
    return last


def _profile(temperature: CellField) -> tuple[Tensor, Tensor]:
    """Cell temperature ordered by height."""
    centers = temperature.grid.cell_centers
    order = torch.argsort(centers[:, 1])
    return centers[order, 1], temperature.data[order]


def _plot(y_coord: Tensor, temperature: Tensor) -> None:
    """Exact profile with the cell values on top of it."""
    y_line = torch.linspace(0.0, 1.0, 50)
    figure, axis = plt.subplots(figsize=(6.0, 5.0))
    axis.plot(
        (_WALL * y_line).numpy(),
        y_line.numpy(),
        color="black",
        linewidth=1.5,
        label=f"exact T = {_WALL:.3f} y",
    )
    axis.axvline(1.0, color="0.6", linestyle="--", label="ambient Ta = 1")
    axis.plot(
        temperature.numpy(),
        y_coord.numpy(),
        marker="o",
        linestyle="none",
        color="C0",
        label="gridfoam",
    )
    axis.set_xlabel("T")
    axis.set_ylabel("y")
    axis.legend(frameon=False)
    axis.set_xlim(-0.05, 1.05)
    axis.set_ylim(0.0, 1.0)
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
