"""Re–Cd curves and the optional mesh sensitivity report."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, NullFormatter, StrMethodFormatter

from ..results import reference

STYLE = {
    "gridfoam": ("gridfoam", "#007873", "o"),
    "openfoam": ("OpenFOAM", "#be551f", "s"),
}
SHAPES = {"sphere": "Sphere", "cylinder": "Circular cylinder", "cube": "Cube"}
REFERENCES = {"sphere": "Clift et al.", "cylinder": "Sucker & Brauer"}


def _delta(cd: float | None, baseline: float | None) -> float | None:
    if cd is None or not baseline:
        return None
    return 100 * (cd / baseline - 1)


def _measurements(runs: list[dict], grid: bool) -> list[dict]:
    lookup = {
        (r["shape"], r["re"], r["mesh"], r["solver"]): r["cd"] for r in runs
    }
    rows = []
    for run in runs:
        row = {k: v for k, v in run.items() if k != "path"}
        shape, re = row["shape"], row["re"]
        solver, mesh, cd = row["solver"], row["mesh"], row["cd"]
        if grid:
            fine = lookup.get((shape, re, "fine", solver))
            row["delta_fine_pct"] = _delta(cd, fine) if mesh != "fine" else None
        else:
            baseline = lookup.get((shape, re, mesh, "openfoam"))
            row["reference"] = reference(shape, re)
            row["delta_openfoam_pct"] = (
                _delta(cd, baseline) if solver == "gridfoam" else None
            )
            row["delta_correlation_pct"] = _delta(cd, row["reference"])
        rows.append(row)
    return rows


def _series(ax: plt.Axes, rows: list[dict], field: str, x: str = "re") -> None:
    for solver, (label, color, marker) in STYLE.items():
        points = [r for r in rows if r["solver"] == solver]
        if not any(r[field] is not None for r in points):
            continue
        xs = [r[x] for r in points]
        ys = [r[field] for r in points]
        # Keep both markers visible when the solver values coincide.
        size, order = (5, 3) if solver == "gridfoam" else (7, 2)
        ax.plot(
            xs,
            ys,
            color=color,
            label=label,
            marker=marker,
            lw=1.6,
            markersize=size,
            zorder=order,
        )
        for r in points:
            if r["mode"] == "PIMPLE" and r[field] is not None:
                ax.plot(
                    r[x],
                    r[field],
                    marker,
                    color=color,
                    markerfacecolor="white",
                    markersize=size,
                    zorder=order,
                )
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(True, which="both", alpha=0.22)
    if x == "re":
        ax.set_xlabel("Re")
        ax.set_xscale("log")
        values = sorted({r["re"] for r in rows})
        if len(values) <= 10:
            ax.set_xticks(values, [f"{v:g}" for v in values])
            ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_xlabel("Surface resolution D/h")
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32], ["8", "16", "32"])
        ax.set_xlim(7, 36)
    if not ax.lines:
        message = "No accepted results"
        if any(r["cd"] is not None for r in rows):
            message = "No matching baseline"
            if field == "delta_correlation_pct" and rows[0]["shape"] == "cube":
                message = "No cube correlation"
        ax.text(
            0.5,
            0.75,
            message,
            transform=ax.transAxes,
            ha="center",
            color="#73563d",
        )
    if field.startswith("delta_"):
        ax.axhline(0, color="#707784", lw=1, ls="--")


def _overview(folder: Path, groups: dict[str, list[dict]]) -> None:
    names = [name for name in SHAPES if name in groups]
    fig, axes = plt.subplots(
        1,
        len(names),
        figsize=(max(5.2, 4.7 * len(names)), 4.3),
        squeeze=False,
        layout="constrained",
    )
    for ax, name in zip(axes[0], names, strict=True):
        rows = groups[name]
        _series(ax, rows, "cd")
        ax.set(title=SHAPES[name], ylabel="Cd", yscale="log")
        if name in REFERENCES:
            xs = np.geomspace(rows[0]["re"], rows[-1]["re"], 200)
            ys = [reference(name, re) for re in xs]
            if any(y is not None for y in ys):
                ax.plot(
                    xs,
                    ys,
                    "k--",
                    lw=1.2,
                    label=REFERENCES[name],
                    marker="_" if xs[0] == xs[-1] else None,
                )
        low, high = ax.get_ylim()
        if high / low >= 4:
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_minor_formatter(NullFormatter())
        else:
            ax.yaxis.set_minor_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        if ax.lines:
            ax.legend(frameon=False, fontsize=9)
    title = f"Re–Cd   /   {folder.name}"
    if any(
        r["mode"] == "PIMPLE" and r["cd"] is not None
        for group in groups.values()
        for r in group
    ):
        title += "    ·    Hollow markers show means"
    fig.suptitle(title, weight="bold", color="#173649")
    fig.savefig(folder / "re_vs_cd.png", dpi=160)
    plt.close(fig)


def _details(path: Path, rows: list[dict], grid: bool) -> None:
    row = rows[0]
    fields = (
        (
            ("cd", "Drag coefficient"),
            ("delta_fine_pct", "Difference vs D/32 (%)"),
        )
        if grid
        else (
            ("delta_openfoam_pct", "Difference vs OpenFOAM (%)"),
            ("delta_correlation_pct", "Difference vs correlation (%)"),
        )
    )
    fields += (
        ("pressure", "Pressure contribution"),
        ("viscous", "Viscous contribution"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for ax, (field, label) in zip(axes.flat, fields, strict=True):
        _series(ax, rows, field, "D_over_h" if grid else "re")
        ax.set_ylabel(label)
    lower = min(0, *(ax.get_ylim()[0] for ax in axes[1]))
    upper = max(ax.get_ylim()[1] for ax in axes[1])
    for ax in axes[1]:
        ax.set_ylim(lower, upper)
    if axes[1, 0].lines:
        axes[1, 0].legend(frameon=False)
    condition = f"Re {row['re']:g}" if grid else row["mesh"]
    count = sum(r["cd"] is not None for r in rows)
    fig.suptitle(
        f"{SHAPES[row['shape']]}   /   {condition}"
        f"    ·    {count} of {len(rows)} accepted",
        weight="bold",
        color="#173649",
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report(folder: Path, runs: list[dict], *, grid: bool = False) -> None:
    """Compute differences only at plot time from accepted Cd values."""
    groups = defaultdict(list)
    for row in _measurements(runs, grid):
        key = row["shape"]
        if grid:
            key += f"_re_{row['re']:g}"
        groups[key].append(row)
    if grid:
        groups = {
            key: rows
            for key, rows in groups.items()
            if any(sum(r["solver"] == s for r in rows) > 1 for s in STYLE)
        }
        if not groups:
            raise ValueError(
                "Grid comparison needs at least two meshes "
                "for the same case, Re and solver."
            )
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "report.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(next(iter(groups.values()))[0]))
        writer.writeheader()
        for rows in groups.values():
            writer.writerows(rows)
    if not grid:
        _overview(folder, groups)
    for name, rows in groups.items():
        _details(folder / f"{name}.png", rows, grid)
