"""Plot wall and solver time against cell count without a display."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from tests.profile.benchmark_results import read_rows

type Series = dict[tuple[str, str], list[tuple[int, float]]]

PANELS = (
    ("mean_s", "Mean wall time [s]", "mesh + initialization + solve"),
    ("solve_s", "Solver time [s]", "fixed SIMPLE iterations"),
)


def _series(rows: list[dict[str, str]], column: str) -> Series:
    """Points of ``column`` per solver and device, skipping empty cells."""
    series: Series = defaultdict(list)
    for row in rows:
        value = row.get(column, "")
        if value == "":
            continue
        key = (row["solver"], f"{row['device']}, {row['cpu_threads']} thr")
        series[key].append((int(row["n_cells"]), float(value)))
    return series


def _draw(axes: Axes, series: Series, ylabel: str, title: str) -> None:
    for (solver, device), points in sorted(series.items()):
        points.sort()
        cells, seconds = zip(*points, strict=True)
        axes.plot(cells, seconds, marker="o", label=f"{solver} ({device})")
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlabel("Number of cells")
    axes.set_ylabel(ylabel)
    axes.set_title(title)
    axes.grid(True, which="both", alpha=0.3)
    if series:
        axes.legend(fontsize="small")


def plot_cells_vs_time(csv_path: Path, png_path: Path) -> None:
    """Draw wall time and solver time per solver, device and threads.

    Parameters
    ----------
    csv_path : Path
        CSV written by :func:`tests.profile.benchmark_results.write_rows`.
    png_path : Path
        Destination PNG; parent directories are created.
    """
    rows = read_rows(csv_path)
    figure = Figure(figsize=(12.8, 4.8))
    FigureCanvasAgg(figure)
    for index, (column, ylabel, scope) in enumerate(PANELS, start=1):
        _draw(
            figure.add_subplot(1, len(PANELS), index),
            _series(rows, column),
            ylabel,
            f"motorBike: {scope}",
        )
    figure.tight_layout()
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(png_path, dpi=150)
