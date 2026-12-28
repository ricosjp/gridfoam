"""Kovasznay's exact steady Navier-Stokes solution at Re = 40.

``lambda = Re/2 - sqrt((Re/2)^2 + 4 pi^2)`` and

``u = 1 - exp(lambda x) cos(2 pi y)``
``v = lambda/(2 pi) exp(lambda x) sin(2 pi y)``

The domain is ``[-0.5, 1] x [-0.5, 1.5]``.  Walls take the exact
velocity.  The second figure is the velocity L2 error against mesh
size, with a slope-2 line.

Run from the repository root:

    uv run python -m verifications.analytical.kovasznay.run
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from verifications._common import save_figure
from verifications._kovasznay import (
    CASE,
    MESHES,
    set_exact_walls,
    u_exact,
    v_exact,
)

from gridfoam.meta.config import load_config
from gridfoam.runner import Runner, StepResult

_STATION = 0.0
_HERE = Path(__file__).resolve().parent
_PROFILE = _HERE / "plots" / "profile.png"
_ORDER = _HERE / "plots" / "convergence.png"


def main() -> None:
    """Solve three meshes, then write the profile and the error slope."""
    errors: list[tuple[float, float]] = []
    finest: StepResult | None = None
    for nx, ny in MESHES:
        state = _run(nx, ny)
        error = _velocity_l2(state)
        errors.append((1.5 / nx, error))
        finest = state
        print(
            f"{nx}x{ny}: L2 = {error:.3e}, steps {state.index}, "
            f"converged {state.converged}"
        )
        if not state.converged:
            raise SystemExit(f"{nx}x{ny} did not reach the residual control")
    if finest is None:
        raise RuntimeError("no mesh was solved")
    orders = [
        math.log(errors[i][1] / errors[i + 1][1])
        / math.log(errors[i][0] / errors[i + 1][0])
        for i in range(len(errors) - 1)
    ]
    print("observed orders " + ", ".join(f"{item:.2f}" for item in orders))
    _plot_profile(finest, MESHES[-1][0])
    _plot_order(errors)
    print(_PROFILE)
    print(_ORDER)
    # Observed: 3e-3 and order 2.1 on the finest pair.
    if errors[-1][1] > 1e-2 or orders[-1] < 1.7:
        raise SystemExit("Kovasznay error did not fall with the mesh")


def _run(nx: int, ny: int) -> StepResult:
    """One steady solve on an ``nx`` by ``ny`` mesh."""
    config = load_config(CASE)
    config = config.model_copy(
        update={
            "fluxel": config.fluxel.model_copy(
                update={"root_resolution": (nx, ny, 1)}
            )
        }
    )
    return Runner.from_config(config).run(before_step=set_exact_walls)


def _velocity_l2(state: StepResult) -> float:
    """Volume-weighted L2 norm of the velocity error."""
    velocity = state.velocity
    centers = velocity.grid.cell_centers
    error = torch.zeros_like(velocity.data)
    error[:, 0] = velocity.data[:, 0] - u_exact(centers[:, 0], centers[:, 1])
    error[:, 1] = velocity.data[:, 1] - v_exact(centers[:, 0], centers[:, 1])
    volume = velocity.grid.cell_volumes
    total = torch.sum(torch.sum(error * error, dim=1) * volume)
    return float(torch.sqrt(total / torch.sum(volume)))


def _plot_profile(state: StepResult, nx: int) -> None:
    """``u`` and ``v`` at ``x = 0`` on the finest mesh."""
    velocity = state.velocity
    centers = velocity.grid.cell_centers
    index = torch.round((centers[:, 0] + 0.5) / 1.5 * nx - 0.5).to(torch.long)
    station = round((_STATION + 0.5) / 1.5 * nx - 0.5)
    mask = index == station
    order = torch.argsort(centers[mask, 1])
    y_coord = centers[mask, 1][order]
    x_value = float(centers[mask, 0][order][0])
    y_line = torch.linspace(-0.5, 1.5, 400)
    x_line = torch.full_like(y_line, x_value)
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 4.2))
    axes[0].plot(
        u_exact(x_line, y_line).numpy(),
        y_line.numpy(),
        color="black",
        label="exact",
    )
    axes[0].plot(
        velocity.data[mask, 0][order].numpy(),
        y_coord.numpy(),
        marker="o",
        linestyle="none",
        label="numerical",
    )
    axes[0].set_xlabel("u")
    axes[0].set_ylabel("y")
    axes[0].set_title(f"x = {x_value:.3f}")
    axes[0].legend(loc="best")
    axes[1].plot(
        v_exact(x_line, y_line).numpy(),
        y_line.numpy(),
        color="black",
        label="exact",
    )
    axes[1].plot(
        velocity.data[mask, 1][order].numpy(),
        y_coord.numpy(),
        marker="o",
        linestyle="none",
        label="numerical",
    )
    axes[1].set_xlabel("v")
    axes[1].set_ylabel("y")
    axes[1].set_title(f"x = {x_value:.3f}")
    axes[1].legend(loc="best")
    figure.suptitle("Kovasznay flow, Re = 40")
    figure.tight_layout()
    save_figure(figure, _PROFILE)


def _plot_order(errors: list[tuple[float, float]]) -> None:
    """Log-log velocity error with a second-order reference."""
    spacing = [item[0] for item in errors]
    values = [item[1] for item in errors]
    ratio = values[-1] / spacing[-1] ** 2
    guide = [ratio * item**2 for item in spacing]
    figure, axis = plt.subplots(figsize=(5.5, 4.5))
    axis.loglog(spacing, guide, color="black", label="slope 2")
    axis.loglog(
        spacing,
        values,
        marker="o",
        linestyle="none",
        label="velocity L2",
    )
    axis.set_xlabel("h")
    axis.set_ylabel("L2 error")
    axis.set_title("Kovasznay grid convergence")
    axis.legend(loc="best")
    figure.tight_layout()
    save_figure(figure, _ORDER)


if __name__ == "__main__":
    main()
