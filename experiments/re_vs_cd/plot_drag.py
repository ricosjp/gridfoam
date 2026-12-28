"""Report matched drag and the histories behind accepted or excluded points."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

from .cases import MESHES, OUTPUTS, STUDIES
from .results import DURATION, RESIDUAL, reference

STYLE = {
    "gridfoam": ("gridfoam", "#007873", "o"),
    "openfoam": ("OpenFOAM", "#be551f", "s"),
}
DELTA = {
    "comparison": "vs OpenFOAM",
    "validation": "vs correlation",
    "grid": "vs D/32",
}
REFERENCES = {"sphere": "Clift et al.", "cylinder": "Sucker & Brauer"}


def _load(folder: Path) -> list[dict]:
    """Read only completed runs for this study, never legacy last-row values."""
    rows = []
    conditions = {}
    for path in sorted(folder.glob("*/*/*/re_*/summary.json")):
        row = json.loads(path.read_text())
        ctx = row.pop("context")
        level = ctx.pop("level")
        relative = path.relative_to(folder).parts
        if (
            relative[:3] != (row["mesh"], row["shape"], row["solver"])
            or level != MESHES[row["mesh"]]
            or row["study"] != folder.name
        ):
            raise ValueError(f"Incompatible mesh or run label at {path}")
        row["D_over_h"] = 2 ** (level + 1)
        key = (row["shape"], row["re"])
        signature = (row.pop("geometry"), ctx)
        if conditions.setdefault(key, signature) != signature:
            raise ValueError(f"Incompatible inputs for {key} at {path}")
        row["path"] = path.parent / "history.csv"
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"No completed runs in {folder}")
    return sorted(
        rows, key=lambda r: (r["shape"], r["re"], r["D_over_h"], r["solver"])
    )


def _deltas(rows: list[dict], study: str) -> None:
    lookup = {
        (r["shape"], r["re"], r["mesh"], r["solver"]): r["cd"] for r in rows
    }
    for row in rows:
        shape, re, solver = row["shape"], row["re"], row["solver"]
        row["reference"] = None
        baseline = None
        if study == "validation":
            row["reference"] = baseline = reference(shape, re)
        elif study == "grid" and row["mesh"] != "fine":
            baseline = lookup.get((shape, re, "fine", solver))
        elif study == "comparison" and solver == "gridfoam":
            baseline = lookup.get((shape, re, row["mesh"], "openfoam"))
        row["delta_pct"] = None
        if baseline and row["cd"] is not None:
            row["delta_pct"] = 100 * (row["cd"] / baseline - 1)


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
        data = np.genfromtxt(r["path"], delimiter=",", names=True, ndmin=1)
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
    fig.savefig(folder / f"{name}_{mesh}_re_{re:g}.png", dpi=145)
    plt.close(fig)


def _window(axes: np.ndarray, transient: bool, end: float) -> None:
    if transient and end >= 2 * DURATION:
        axes[0].set_title("Final drag window", fontsize=10)
        axes[1].set_title("Lift after tU/D = 1", fontsize=10)
        axes[1].axvspan(end - DURATION, end, color="#087a76", alpha=0.09)


def _panel(folder: Path, rows: list[dict], study: str, stem: str) -> None:
    row = rows[0]
    grid = study == "grid"
    xkey = "D_over_h" if grid else "re"
    by = f"Re {row['re']:g}" if grid else row["mesh"]
    available = [r for r in rows if r["cd"] is not None]
    title = f"{row['shape'].title()}   /   {study.title()}   /   {by}"
    title += f"     ·     {len(available)} of {len(rows)} accepted"
    fig, axes = _axes(title)
    _series(axes, rows, xkey)
    axes[1].axhline(0, color="#707784", lw=1, ls="--")
    axes[0].legend(frameon=False, fontsize=9)
    _scales(axes, rows, study, xkey, available)
    fig.savefig(folder / f"{stem}.png", dpi=145)
    plt.close(fig)


def _series(axes: np.ndarray, rows: list[dict], xkey: str) -> None:
    row = rows[0]
    groups = defaultdict(list)
    for r in rows:
        groups[r["solver"], r["mode"]].append(r)
    for (solver, mode), series in groups.items():
        label, color, marker = STYLE[solver]
        if mode == "PIMPLE":
            label += " (mean)"
        for ax, key in zip(
            axes, ("cd", "delta_pct", "pressure", "viscous"), strict=True
        ):
            ax.plot(
                [r[xkey] for r in series],
                [r[key] for r in series],
                label=label,
                marker=marker,
                markerfacecolor="white" if mode == "PIMPLE" else color,
                color=color,
                lw=1.4,
            )
    if row["reference"] is not None:
        shape = row["shape"]
        xs = np.geomspace(rows[0]["re"], rows[-1]["re"], 180)
        axes[0].plot(
            xs,
            [reference(shape, x) for x in xs],
            "k--",
            label=REFERENCES[shape],
            marker="_" if xs[0] == xs[-1] else None,
        )


def _scales(
    axes: np.ndarray,
    rows: list[dict],
    study: str,
    xkey: str,
    available: list[dict],
) -> None:
    grid = study == "grid"
    unique = sorted({r[xkey] for r in rows})
    has_difference = any(r["delta_pct"] is not None for r in rows)
    for ax, ylabel in zip(
        axes,
        (
            "Drag coefficient",
            f"Difference {DELTA[study]} (%)",
            "Pressure contribution",
            "Viscous contribution",
        ),
        strict=True,
    ):
        ax.set(
            xlabel="D/h at surface (target)" if grid else "Re", ylabel=ylabel
        )
        _ticks(ax, unique, grid)
    if not available:
        for ax in axes:
            _notice(ax, "No accepted results")
    elif not has_difference:
        _notice(axes[1], "No matching baseline")
    if not grid and available and unique[-1] / unique[0] > 10:
        axes[0].set_yscale("log")
    _component_limits(axes, available)


def _ticks(ax: plt.Axes, unique: list[float], grid: bool) -> None:
    if grid:
        ax.set_xscale("log", base=2)
        ax.set_xlim(7, 36)
        ax.set_xticks([8, 16, 32], ["8", "16", "32"])
    elif len(unique) > 1:
        ax.set_xscale("log")
        ax.set_xlim(unique[0] * 0.9, unique[-1] * 1.1)
        if len(unique) <= 10:
            ax.set_xticks(unique, [f"{x:g}" for x in unique])
            ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_xticks(unique)


def _notice(ax: plt.Axes, message: str) -> None:
    ax.text(
        0.5, 0.75, message, transform=ax.transAxes, ha="center", color="#73563d"
    )


def _component_limits(axes: np.ndarray, available: list[dict]) -> None:
    # A common scale keeps small pressure differences in proportion.
    if available:
        top = max(axes[2].get_ylim()[1], axes[3].get_ylim()[1])
        bottom = min(0, axes[2].get_ylim()[0], axes[3].get_ylim()[0])
        for ax in axes[2:]:
            ax.set_ylim(bottom, top)


def report(root: Path, study: str) -> Path:
    """Rebuild the same table and plots without launching a solver."""
    folder = root / study
    rows = _load(folder)
    _deltas(rows, study)
    output = folder / "report.csv"
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, [k for k in rows[0] if k != "path"], extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)
    histories = defaultdict(list)
    panels = defaultdict(list)
    for row in rows:
        name, mesh, re = row["shape"], row["mesh"], row["re"]
        histories[name, mesh, re].append(row)
        if study == "grid":
            stem = f"{name}_re_{re:g}"
        else:
            stem = name if mesh == "coarse" else f"{name}_{mesh}"
        panels[stem].append(row)
    for pair in histories.values():
        _history(folder, pair)
    for stem, series in panels.items():
        _panel(folder, series, study, stem)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, default="comparison")
    parser.add_argument("--output", type=Path, default=OUTPUTS)
    args = parser.parse_args()
    print(report(args.output, args.study))


if __name__ == "__main__":
    main()
