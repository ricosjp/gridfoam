"""Lid-driven cavity centerlines against Ghia, Ghia and Shin (1982).

Shared by ``ghia_cavity`` (Re = 100) and ``ghia_re1000``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.axes import Axes
from torch import Tensor
from verifications._common import save_figure
from verifications._report import write_table

from gridfoam.core.fields import CellField
from gridfoam.runner import Runner, StepResult

type Samples = tuple[tuple[float, float], ...]


def check_cavity(
    case: Path,
    plot: Path,
    *,
    cells: int,
    reynolds: int,
    u_samples: Samples,
    v_samples: Samples,
    tolerance: float,
) -> None:
    """Run SIMPLE and write the two centerline profiles.

    Parameters
    ----------
    case : pathlib.Path
        Case file of the ``cells`` x ``cells`` cavity.
    plot : pathlib.Path
        Destination PNG.
    cells : int
        Cells per side.
    reynolds : int
        Reynolds number shown in the plot title.
    u_samples : tuple
        ``(y, u)`` on the vertical centerline.
    v_samples : tuple
        ``(x, v)`` on the horizontal centerline.
    tolerance : float
        Largest accepted mean gap of either centerline.

    Raises
    ------
    SystemExit
        If the run did not converge or a centerline left the samples.
    """
    state = _run(case)
    y_coord, u_vel = _line(state.velocity, cells, along=1, component=0)
    x_coord, v_vel = _line(state.velocity, cells, along=0, component=1)
    u_error = _mean_gap(y_coord, u_vel, u_samples)
    v_error = _mean_gap(x_coord, v_vel, v_samples)
    print(
        f"steps {state.index}, converged {state.converged}, "
        f"|u| {u_error:.3f}, |v| {v_error:.3f}"
    )
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 4.2))
    y_ref = [item[0] for item in u_samples]
    u_ref = [item[1] for item in u_samples]
    x_ref = [item[0] for item in v_samples]
    v_ref = [item[1] for item in v_samples]
    _plot_line(axes[0], (u_vel, y_coord), (u_ref, y_ref), ("u", "y"), "x = 0.5")
    _plot_line(axes[1], (x_coord, v_vel), (x_ref, v_ref), ("x", "v"), "y = 0.5")
    figure.suptitle(f"Lid-driven cavity, Re = {reynolds}")
    figure.tight_layout()
    save_figure(figure, plot)
    print(plot)
    if not state.converged:
        raise SystemExit("cavity did not reach the residual control")
    write_table(
        plot,
        ["Re", "Steps", "Mean |Δu|", "Mean |Δv|", "Limit on each"],
        [
            (
                reynolds,
                state.index,
                f"{u_error:.4f}",
                f"{v_error:.4f}",
                tolerance,
            )
        ],
    )
    if not (u_error <= tolerance and v_error <= tolerance):
        raise SystemExit("centerline left the Ghia sample")


def _run(case: Path) -> StepResult:
    """Steady cavity. Stop early when the residual control is met."""
    last: StepResult | None = None
    for state in Runner.from_config(case).iterate():
        last = state
    if last is None:
        raise RuntimeError("cavity took no step")
    return last


def _line(
    velocity: CellField, cells: int, *, along: int, component: int
) -> tuple[Tensor, Tensor]:
    """Cell values on the center row, ordered along ``along``."""
    centers = velocity.grid.cell_centers
    across = 1 - along
    index = torch.round(centers[:, across] * cells - 0.5).to(torch.long)
    mask = index == cells // 2
    order = torch.argsort(centers[mask, along])
    return centers[mask, along][order], velocity.data[mask, component][order]


def _mean_gap(position: Tensor, values: Tensor, reference: Samples) -> float:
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


def _plot_line(
    axis: Axes,
    numerical: tuple[Tensor, Tensor],
    reference: tuple[list[float], list[float]],
    labels: tuple[str, str],
    title: str,
) -> None:
    """Numerical curve with the Ghia symbols on top, as ``(x, y)`` pairs."""
    axis.plot(
        numerical[0].numpy(),
        numerical[1].numpy(),
        color="black",
        label="numerical",
    )
    axis.plot(*reference, marker="o", linestyle="none", label="Ghia")
    axis.set_xlabel(labels[0])
    axis.set_ylabel(labels[1])
    axis.set_title(title)
    axis.legend(loc="best")
