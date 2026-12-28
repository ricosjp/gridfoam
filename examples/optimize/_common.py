"""Shared SGD loop for the standalone gridfoam inverse examples."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from examples._differentiable import probe as probe
from examples._differentiable import solve as solve
from torch import Tensor, nn

type History = list[tuple[int, float, float]]


def fit_probe(
    forward: Callable[[Tensor], Tensor],
    plot: Path,
    *,
    label: str,
    observation: str,
    initial: float,
    truth: float,
    steps: int,
    lr: float,
    log_scale: bool = False,
) -> None:
    """Fit one scalar to a synthetic probe. Track physical values."""
    with torch.no_grad():
        target = forward(torch.tensor(truth, dtype=torch.float64)).detach()
    print(f"target {observation} = {float(target):.4f}")
    start = math.log(initial) if log_scale else initial
    parameter = nn.Parameter(torch.tensor(start, dtype=torch.float64))
    optimizer = torch.optim.SGD([parameter], lr=lr)
    history: History = []

    def value() -> Tensor:
        return parameter.exp() if log_scale else parameter

    for step in range(1, steps + 1):
        optimizer.zero_grad()
        loss = (forward(value()) - target).square()
        loss.backward()
        optimizer.step()
        current = float(value().detach())
        loss_num = float(loss.detach())
        history.append((step, loss_num, current))
        print(
            f"{label} step {step:3d}  loss={loss_num:.3e}  value={current:.4f}"
        )
    plot_history(history, plot, label, initial=initial, truth=truth)
    recovered = history[-1][2]
    print(f"recovered {label} = {recovered:.4f}  (truth {truth})")
    if not abs(recovered - truth) <= 0.005 * abs(truth):
        raise SystemExit(f"{label} missed the target by more than 0.5%")


def x_velocity(speed: Tensor) -> Tensor:
    """Embed a trainable speed in a three-component boundary velocity."""
    return torch.stack([speed, speed.new_zeros(()), speed.new_zeros(())])


def plot_history(
    history: History, path: Path, ylabel: str, *, initial: float, truth: float
) -> None:
    """Align pre-update losses with the parameter that produced them."""
    steps = [row[0] for row in history]
    losses = [row[1] for row in history]
    values = [initial, *(row[2] for row in history)]
    figure, (estimate, error) = plt.subplots(
        1, 2, figsize=(8.0, 3.4), layout="constrained"
    )
    estimate.axhline(truth, color="0.3", ls="--", label=f"Target {truth:g}")
    estimate.plot([0, *steps], values, ".-", label=f"Final {values[-1]:.4g}")
    estimate.set(ylabel=ylabel, xlabel="Completed updates")
    estimate.legend(frameon=False)
    error.semilogy([step - 1 for step in steps], losses, ".-")
    error.set(xlabel="Completed updates", ylabel="Squared probe error")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)
    print(path)
