"""HTC wall recovering the isothermal conduction profile.

Cold wall ``T = 0``. Hot wall uses
``externalWallHeatFluxTemperature`` coefficient mode with large ``h``
and ``Ta = 1``, so the solution stays ``T = y``.

Run from the repository root:

    uv run python validations/heat/wall_htc/run.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.runner import Runner, RunState

_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "profile.png"


def main() -> None:
    """Solve the HTC slab and write the straight profile."""
    state = _run()
    y_coord, temperature = _profile(state.fields["T"])
    error = float((temperature - y_coord).abs().max())
    speed = float(state.velocity.data.norm(dim=1).max())
    print(
        f"steps {state.index}, converged {state.converged}, "
        f"max |T - y| = {error:.3e}, max |U| = {speed:.3e}"
    )
    _plot(y_coord, temperature)
    print(_PLOT)
    if error > 1.0e-3 or speed > 1.0e-8:
        raise SystemExit("wall HTC left the straight temperature")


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
    """Straight line with the cell values on top of it."""
    y_line = torch.linspace(0.0, 1.0, 50)
    figure, axis = plt.subplots(figsize=(6.0, 5.0))
    axis.plot(
        y_line.numpy(),
        y_line.numpy(),
        color="black",
        linewidth=1.5,
        label="T = y",
    )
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
