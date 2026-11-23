"""Lid-driven cavity at Re = 100 against Ghia, Ghia and Shin (1982).

The centreline samples are Tables I (u) and II (v) of that paper.  The
mesh is 41x41, coarser than Ghia's 129x129.

Run from the repository root:

    uv run python validations/flow/ghia_cavity/run.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.runner import Runner, RunState

_N = 41
_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "centrelines.png"
# y, u on the vertical centreline. x, v on the horizontal centreline.
_U = (
    (0.0000, 0.00000),
    (0.0547, -0.03717),
    (0.0625, -0.04192),
    (0.0703, -0.04775),
    (0.1016, -0.06434),
    (0.1719, -0.10150),
    (0.2813, -0.15662),
    (0.4531, -0.21090),
    (0.5000, -0.20581),
    (0.6172, -0.13641),
    (0.7344, 0.00332),
    (0.8516, 0.23151),
    (0.9531, 0.68717),
    (0.9609, 0.73722),
    (0.9688, 0.78871),
    (0.9766, 0.84123),
    (1.0000, 1.00000),
)
_V = (
    (0.0000, 0.00000),
    (0.0625, 0.09233),
    (0.0703, 0.10091),
    (0.0781, 0.10890),
    (0.0938, 0.12317),
    (0.1563, 0.16077),
    (0.2266, 0.17507),
    (0.2344, 0.17527),
    (0.5000, 0.05454),
    (0.8047, -0.24533),
    (0.8594, -0.22445),
    (0.9063, -0.16914),
    (0.9453, -0.10313),
    (0.9531, -0.08864),
    (0.9609, -0.07391),
    (0.9688, -0.05906),
    (1.0000, 0.00000),
)


def main() -> None:
    """Run SIMPLE and write the two centreline profiles."""
    state = _run()
    y_coord, u_vel = _line(state.velocity, along=1, component=0)
    x_coord, v_vel = _line(state.velocity, along=0, component=1)
    u_error = _mean_gap(y_coord, u_vel, _U)
    v_error = _mean_gap(x_coord, v_vel, _V)
    print(
        f"steps {state.index}, converged {state.converged}, "
        f"|u| {u_error:.3f}, |v| {v_error:.3f}"
    )
    _plot(y_coord, u_vel, x_coord, v_vel)
    print(_PLOT)
    if not state.converged:
        raise SystemExit("cavity did not reach the residual control")
    # About 3x the converged error: Re = 50 (0.018) or Stokes flow fails.
    if u_error > 0.008 or v_error > 0.008:
        raise SystemExit("centreline left the Ghia sample")


def _run() -> RunState:
    """Steady cavity. Stop early when the residual control is met."""
    last: RunState | None = None
    for state in Runner.from_config(_CASE).iterate():
        last = state
    if last is None:
        raise RuntimeError("cavity took no step")
    return last


def _line(
    velocity: CellField, *, along: int, component: int
) -> tuple[Tensor, Tensor]:
    """Cell values on the centre row, ordered along ``along``."""
    centers = velocity.grid.cell_centers
    across = 1 - along
    index = torch.round(centers[:, across] * _N - 0.5).to(torch.long)
    mask = index == _N // 2
    order = torch.argsort(centers[mask, along])
    return centers[mask, along][order], velocity.data[mask, component][order]


def _mean_gap(
    position: Tensor, values: Tensor, reference: tuple[tuple[float, float], ...]
) -> float:
    """Mean absolute gap between the line and Ghia's interior samples."""
    place = torch.tensor([item[0] for item in reference], dtype=position.dtype)
    sample = torch.tensor([item[1] for item in reference], dtype=values.dtype)
    inside = (place > float(position[0])) & (place < float(position[-1]))
    guessed = _interp(position, values, place[inside])
    return float((guessed - sample[inside]).abs().mean())


def _interp(position: Tensor, values: Tensor, place: Tensor) -> Tensor:
    """Linear interpolation. ``position`` is strictly increasing."""
    upper = torch.searchsorted(position, place)
    upper = torch.clamp(upper, min=1, max=position.shape[0] - 1)
    lower = upper - 1
    span = position[upper] - position[lower]
    weight = (place - position[lower]) / span
    return values[lower] * (1.0 - weight) + values[upper] * weight


def _plot(
    y_coord: Tensor, u_vel: Tensor, x_coord: Tensor, v_vel: Tensor
) -> None:
    """Ghia symbols on the numerical centreline curves."""
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 4.2))
    y_ref = [item[0] for item in _U]
    u_ref = [item[1] for item in _U]
    axes[0].plot(
        u_vel.numpy(), y_coord.numpy(), color="black", label="numerical"
    )
    axes[0].plot(u_ref, y_ref, marker="o", linestyle="none", label="Ghia")
    axes[0].set_xlabel("u")
    axes[0].set_ylabel("y")
    axes[0].set_title("x = 0.5")
    axes[0].legend(loc="best")
    x_ref = [item[0] for item in _V]
    v_ref = [item[1] for item in _V]
    axes[1].plot(
        x_coord.numpy(), v_vel.numpy(), color="black", label="numerical"
    )
    axes[1].plot(x_ref, v_ref, marker="o", linestyle="none", label="Ghia")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("v")
    axes[1].set_title("y = 0.5")
    axes[1].legend(loc="best")
    figure.suptitle("Lid-driven cavity, Re = 100")
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
