"""Lid-driven cavity at Re = 1000 against Ghia, Ghia and Shin (1982).

The centreline samples are the Re = 1000 columns of Tables I (u) and
II (v) of that paper.  The mesh is 65x65.  Convection is central
(``Gauss linear``).

Run from the repository root:

    uv run python validations/flow/ghia_re1000/run.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.runner import Runner, RunState

_N = 65
_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "centrelines.png"
# y, u on the vertical centreline. x, v on the horizontal centreline.
_U = (
    (0.0000, 0.00000),
    (0.0547, -0.18109),
    (0.0625, -0.20196),
    (0.0703, -0.22220),
    (0.1016, -0.29730),
    (0.1719, -0.38289),
    (0.2813, -0.27805),
    (0.4531, -0.10648),
    (0.5000, -0.06080),
    (0.6172, 0.05702),
    (0.7344, 0.18719),
    (0.8516, 0.33304),
    (0.9531, 0.46604),
    (0.9609, 0.51117),
    (0.9688, 0.57492),
    (0.9766, 0.65928),
    (1.0000, 1.00000),
)
_V = (
    (0.0000, 0.00000),
    (0.0625, 0.27485),
    (0.0703, 0.29012),
    (0.0781, 0.30353),
    (0.0938, 0.32627),
    (0.1563, 0.37095),
    (0.2266, 0.33075),
    (0.2344, 0.32235),
    (0.5000, 0.02526),
    (0.8047, -0.31966),
    (0.8594, -0.42665),
    (0.9063, -0.51550),
    (0.9453, -0.39188),
    (0.9531, -0.33714),
    (0.9609, -0.27669),
    (0.9688, -0.21388),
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
    if u_error > 0.05 or v_error > 0.05:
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
    figure.suptitle("Lid-driven cavity, Re = 1000")
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
