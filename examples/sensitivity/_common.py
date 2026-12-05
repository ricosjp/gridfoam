"""Shared helpers for standalone gridfoam operator-sensitivity examples."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from examples._differentiable import probe as probe
from examples._differentiable import solve as solve
from torch import Tensor


def autograd_grads(
    parameters: Sequence[Tensor],
    objective: Tensor,
) -> tuple[float, ...]:
    """``backward`` once and return ``dJ/dθ`` for each leaf parameter."""
    objective.backward()
    grads: list[float] = []
    for parameter in parameters:
        if parameter.grad is None:
            raise RuntimeError("missing gradient on a sensitivity parameter")
        grads.append(float(parameter.grad))
    return tuple(grads)


def central_fd[K: str](
    names: Sequence[K],
    base: Mapping[K, float],
    eval_fn: Callable[[Mapping[K, float]], float],
    *,
    relative_step: float = 1.0e-3,
) -> tuple[float, ...]:
    """Central finite differences of ``eval_fn`` w.r.t. each named scalar."""
    grads: list[float] = []
    for name in names:
        step = relative_step * max(abs(base[name]), 1.0e-3)
        plus = dict(base)
        minus = dict(base)
        plus[name] = base[name] + step
        minus[name] = base[name] - step
        grads.append((eval_fn(plus) - eval_fn(minus)) / (2.0 * step))
    return tuple(grads)


def report(
    labels: Sequence[str],
    autograd: Sequence[float],
    finite: Sequence[float],
    *,
    objective: float,
    max_rel_err: float,
) -> list[tuple[str, float, float]]:
    """Print autograd vs FD and raise if any relative error is too large."""
    print(f"QoI = {objective:.6f}")
    print(f"{'term':>28}  {'autograd':>12}  {'FD':>12}  {'rel.err':>10}")
    rows: list[tuple[str, float, float]] = []
    for label, adj, fd in zip(labels, autograd, finite, strict=True):
        scale = max(abs(fd), abs(adj), 1.0e-12)
        rel_err = abs(adj - fd) / scale
        rows.append((label, adj, fd))
        print(f"{label:>28}  {adj:12.5e}  {fd:12.5e}  {rel_err:10.3e}")
        if rel_err > max_rel_err:
            raise SystemExit(
                f"autograd and FD disagree for {label} (rel.err={rel_err:.3e})"
            )
    return rows


def plot_comparison(
    rows: Sequence[tuple[str, float, float]],
    path: Path,
    *,
    ylabel: str,
) -> None:
    """Grouped bar chart of autograd and central-FD sensitivities."""
    labels = [row[0] for row in rows]
    autograd = [row[1] for row in rows]
    finite = [row[2] for row in rows]
    index = list(range(len(labels)))
    width = 0.36
    figure, axis = plt.subplots(figsize=(max(6.0, 1.8 * len(labels)), 3.4))
    axis.bar(
        [i - width / 2 for i in index],
        autograd,
        width=width,
        label="autograd",
    )
    axis.bar(
        [i + width / 2 for i in index],
        finite,
        width=width,
        label="central FD",
    )
    axis.axhline(0.0, color="0.5", linewidth=0.8)
    axis.set_xticks(index, labels, rotation=15, ha="right")
    axis.set_ylabel(ylabel)
    axis.legend(frameon=False)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)
    print(path)


def scalar(value: float, *, requires_grad: bool = False) -> Tensor:
    """Float64 CPU scalar, optionally with ``requires_grad``."""
    return torch.tensor(value, dtype=torch.float64, requires_grad=requires_grad)
