"""Shared SGD loop for the standalone gridfoam inverse examples."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from examples._differentiable import probe as probe
from examples._differentiable import solve as solve
from torch import Tensor, nn

type History = list[tuple[int, float, float]]


def fit(
    parameter: nn.Parameter,
    loss_fn: Callable[[], Tensor],
    *,
    steps: int,
    lr: float,
    label: str,
    value_fn: Callable[[nn.Parameter], Tensor] | None = None,
) -> History:
    """Print and return ``(step, loss, value)`` for a scalar parameter.

    ``value_fn`` reports a transformed quantity (for example ``exp`` of a
    log-parameter) while SGD still steps ``parameter`` itself.
    """
    optimizer = torch.optim.SGD([parameter], lr=lr)
    history: History = []
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        loss = loss_fn()
        loss.backward()
        optimizer.step()
        raw = value_fn(parameter) if value_fn is not None else parameter
        value = float(raw.detach())
        loss_value = float(loss.detach())
        history.append((step, loss_value, value))
        print(
            f"{label} step {step:3d}  loss={loss_value:.3e}  value={value:.4f}"
        )
    return history


def plot_history(history: History, path: Path, ylabel: str) -> None:
    """Write a two-panel loss / parameter plot."""
    steps = [row[0] for row in history]
    losses = [row[1] for row in history]
    values = [row[2] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(8.0, 3.2))
    axes[0].semilogy(steps, losses, marker="o")
    axes[0].set_xlabel("SGD step")
    axes[0].set_ylabel("loss")
    axes[1].plot(steps, values, marker="o")
    axes[1].set_xlabel("SGD step")
    axes[1].set_ylabel(ylabel)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)
    print(path)
