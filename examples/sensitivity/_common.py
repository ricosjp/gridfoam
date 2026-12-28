"""Shared helpers for standalone gridfoam operator-sensitivity examples."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from examples._differentiable import probe as probe
from examples._differentiable import solve as solve
from matplotlib.axes import Axes
from matplotlib.ticker import LogFormatterMathtext, NullLocator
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


def _relative_gap(adj: float, fd: float) -> float:
    """Compare unrounded derivatives, including near-zero sensitivities."""
    return abs(adj - fd) / max(abs(fd), abs(adj), 1.0e-12)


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
        rel_err = _relative_gap(adj, fd)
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
    """Show magnitude on a log axis and retain signed derivatives in a table."""
    n = len(rows)
    figure, (dots, table) = plt.subplots(
        2,
        1,
        figsize=(8.2, 1.9 + 1.05 * n),
        height_ratios=(n, n + 1),
        layout="constrained",
    )
    _magnitudes(dots, rows, ylabel)
    _comparison_table(table, rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)
    print(path)


def _magnitudes(
    dots: Axes, rows: Sequence[tuple[str, float, float]], ylabel: str
) -> None:
    """Draw magnitudes with a sign in each marker. Zero has no log position."""
    names = {
        "laplacian(nuEff,U)": "Diffusion",
        "laplacian(alphaEff,T)": "Diffusion",
        "div(phi,U)": "Convection",
        "div(phi,T)": "Convection",
        "div(dev2)": "Stress divergence",
    }
    n = len(rows)
    nonzero = [abs(adj) for _, adj, _ in rows if adj]
    low = math.floor(math.log10(min(nonzero, default=1.0)))
    high = max(low + 1, math.ceil(math.log10(max(nonzero, default=1.0))))
    ticks = range(low, high + 1, math.ceil((high - low) / 7))
    dots.set_xscale("log")
    dots.set_xticks([10.0**i for i in ticks])
    dots.xaxis.set_major_formatter(LogFormatterMathtext())
    dots.xaxis.set_minor_locator(NullLocator())
    dots.set_xlim(10.0**low / 1.6, 10.0**high * 1.6)
    dots.set_ylim(n - 0.5, -0.5)
    dots.set_yticks(range(n), [names.get(k, k) for k, _, _ in rows])
    dots.set_title(
        f"Sensitivity magnitude   ·   {ylabel}   ·   log scale", loc="left"
    )
    dots.grid(axis="x", color="#d7e2ed")
    dots.spines[:].set_visible(False)
    dots.tick_params(length=0, pad=7)
    for i, (_, adj, _) in enumerate(rows):
        color = _color(adj)
        if adj:
            dots.hlines(i, 10.0**low, abs(adj), color=color, linewidth=2)
            dots.plot(abs(adj), i, "o", color=color, markersize=14)
            dots.text(
                abs(adj),
                i,
                "−" if adj < 0 else "+",
                ha="center",
                va="center",
                color="white",
                weight="bold",
            )
        else:
            dots.text(10.0**low, i, "Zero", va="center", color="#556270")


def _color(value: float) -> str:
    return "#1063a5" if value < 0 else "#007766"


def _comparison_table(
    table: Axes, rows: Sequence[tuple[str, float, float]]
) -> None:
    """Keep signed values and relative discrepancies in the same row order."""
    n = len(rows)
    table.set(xlim=(0, 1), ylim=(n + 0.5, -0.5))
    table.axis("off")
    columns = [
        (0.01, "Term"),
        (0.50, "Autograd"),
        (0.77, "Central FD"),
        (0.99, "Relative gap"),
    ]
    for x, title in columns:
        table.text(
            x,
            0,
            title,
            ha="left" if title == "Term" else "right",
            va="center",
            weight="bold",
            color="#183753",
        )
    for i, (label, adj, fd) in enumerate(rows):
        color = _color(adj)
        table.axhline(i + 0.5, color="#d7e2ed", lw=0.8)
        table.text(0.01, i + 1, label, va="center")
        values = (f"{adj:+.5e}", f"{fd:+.5e}", f"{_relative_gap(adj, fd):.2e}")
        for (x, _), value in zip(columns[1:], values, strict=True):
            table.text(
                x,
                i + 1,
                value,
                ha="right",
                va="center",
                family="monospace",
                color=color,
            )


def scalar(value: float, *, requires_grad: bool = False) -> Tensor:
    """Float64 CPU scalar, optionally with ``requires_grad``."""
    return torch.tensor(value, dtype=torch.float64, requires_grad=requires_grad)
