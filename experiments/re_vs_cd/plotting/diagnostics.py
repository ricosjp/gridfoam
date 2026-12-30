"""Force histories and optional solver diagnostics for the same saved run."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..results import DURATION, RESIDUAL, SOLVER_FIELDS, ensure_diagnostics
from .drag import STYLE


def _axes(title: str) -> tuple[plt.Figure, np.ndarray]:
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    fig.suptitle(title, weight="bold", size=14, color="#173649")
    for ax in axes.flat:
        ax.grid(True, alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    return fig, axes.ravel()


def history_start(mode: str, end: float, field: str) -> float:
    """Show periodic drag at the scale of the averaging window."""
    if mode != "PIMPLE" or end < 2 * DURATION:
        return 0
    if field == "cd":
        return end - DURATION
    return 1.0 if field == "lift" else 0


def _history(folder: Path, rows: list[dict]) -> None:
    row = rows[0]
    name, mesh, re = row["shape"], row["mesh"], row["re"]
    transient = row["mode"] == "PIMPLE"
    title = f"{name.title()}   /   Re {re:g}   /   {mesh}   /   {row['mode']}"
    fig, axes = _axes(title)
    end = 0.0
    for r in rows:
        label, color, _ = STYLE[r["solver"]]
        data = np.genfromtxt(
            r["path"] / "history.csv", delimiter=",", names=True, ndmin=1
        )
        end = float(data["t"][-1])
        for ax, field in zip(axes, ("cd", "lift", "u", "p"), strict=True):
            keep = data["t"] >= history_start(r["mode"], end, field)
            ax.plot(
                data["t"][keep],
                data[field][keep],
                label=f"{label} · {r['status']}",
                color=color,
            )
    axes[0].legend(frameon=False, fontsize=9)
    for ax, ylabel in zip(
        axes,
        (
            "Drag coefficient",
            "Lift coefficient",
            "Initial U residual",
            "Initial p residual",
        ),
        strict=True,
    ):
        ax.set(
            xlabel="tU/D" if transient else "SIMPLE iteration", ylabel=ylabel
        )
    for ax in axes[2:]:
        ax.set_yscale("log")
        if not transient:
            ax.axhline(RESIDUAL, color="#707784", ls="--", lw=1)
    _window(axes, transient, end)
    fig.savefig(folder / f"{name}_re_{re:g}.png", dpi=145)
    plt.close(fig)


def _window(axes: np.ndarray, transient: bool, end: float) -> None:
    if transient and end >= 2 * DURATION:
        axes[0].set_title("Final drag window", fontsize=10)
        axes[1].set_title("Lift after tU/D = 1", fontsize=10)
        axes[1].axvspan(end - DURATION, end, color="#087a76", alpha=0.09)


def _solver_detail(folder: Path, rows: list[dict]) -> None:
    fig, axes = plt.subplots(
        3,
        len(rows),
        figsize=(6 * len(rows), 8),
        squeeze=False,
        sharey="row",
        layout="constrained",
    )
    for col, row in enumerate(rows):
        residual, iterations, continuity = axes[:, col]
        label = STYLE[row["solver"]][0]
        residual.set_title(label)
        path = row["path"]
        info = np.genfromtxt(
            path / "solver_info.csv", delimiter=",", names=True, ndmin=1
        )
        for field in SOLVER_FIELDS:
            (line,) = residual.semilogy(
                info["time"], info[f"{field}_initial"], label=field
            )
            residual.semilogy(
                info["time"],
                info[f"{field}_final"],
                "--",
                color=line.get_color(),
                alpha=0.7,
            )
            iterations.plot(info["time"], info[f"{field}_iters"], label=field)
        data = np.genfromtxt(
            path / "continuity_error.csv", delimiter=",", names=True, ndmin=1
        )
        for key in ("local", "global", "cumulative"):
            continuity.semilogy(data["time"], np.abs(data[key]), label=key)
        for ax in axes[:, col]:
            ax.grid(alpha=0.2)
            ax.legend(frameon=False, fontsize=8)
            ax.set_xlabel(
                "Time" if row["mode"] == "PIMPLE" else "SIMPLE iteration"
            )
    axes[0, 0].set_ylabel("Residual (initial solid, final dashed)")
    axes[1, 0].set_ylabel("Linear solver iterations")
    axes[2, 0].set_ylabel("Absolute continuity error")
    row = rows[0]
    fig.suptitle(
        f"{row['shape'].title()}   /   Re {row['re']:g}   /   {row['mesh']}",
        weight="bold",
        color="#173649",
    )
    fig.savefig(folder / f"{row['shape']}_re_{row['re']:g}_solver.png", dpi=145)
    plt.close(fig)


def plot(folder: Path, group: dict[str, dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    _history(folder, list(group.values()))
    available = [
        row
        for solver, row in group.items()
        if ensure_diagnostics(row["path"], solver)
    ]
    if available:
        _solver_detail(folder, available)
