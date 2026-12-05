"""Steady conduction between two isothermal walls.

``d^2 T/dy^2 = 0`` on ``y in [0, 1]``, with ``T(0) = 0`` and ``T(1) = 1``.
The temperature is the straight line ``T = y``.  Expansion is zero, so
the energy equation of buoyantBoussinesq reduces to Laplace's equation.
Fluent and STAR-CCM+ use this planar-wall check for the energy equation,
and OpenFOAM's ``laplacianFoam`` solves the same problem.

Run from the repository root:

    uv run python verifications/analytical/conduction/run.py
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


def main() -> None:
    """Solve the slab and write the straight profile."""
    state = _run()
    y_coord, temperature = _profile(state.fields[TEMPERATURE])
    error = float((temperature - y_coord).abs().max())
    speed = float(state.velocity.data.norm(dim=1).max())
    print(
        f"steps {state.index}, converged {state.converged}, "
        f"max |T - y| = {error:.3e}, max |U| = {speed:.3e}"
    )
    _plot(y_coord, temperature)
    print(_PLOT)
    if error > 1.0e-6 or speed > 1.0e-8:
        raise SystemExit("conduction left the straight temperature")


def _run() -> RunState:
    """Steady SIMPLE. Stop when the residual control is met."""
    last: RunState | None = None
    for state in Runner.from_config(_CASE).iterate():
        last = state
    if last is None:
        raise RuntimeError("conduction took no step")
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
        label="numerical",
    )
    axis.set_xlabel("T")
    axis.set_ylabel("y")
    axis.set_title("Steady wall conduction")
    axis.legend(loc="best")
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
