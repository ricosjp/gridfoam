"""Plot mean wall time against cell count without a display."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from tests.profile.benchmark_results import read_rows


def plot_cells_vs_time(csv_path: Path, png_path: Path) -> None:
    """Draw one line per solver and device from the benchmark CSV.

    Parameters
    ----------
    csv_path : Path
        CSV written by :func:`tests.profile.benchmark_results.write_rows`.
    png_path : Path
        Destination PNG; parent directories are created.
    """
    series: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    for row in read_rows(csv_path):
        key = (row["solver"], row["device"])
        series[key].append((int(row["n_cells"]), float(row["mean_s"])))

    figure = Figure(figsize=(6.4, 4.8))
    FigureCanvasAgg(figure)
    axes = figure.add_subplot()
    for (solver, device), points in sorted(series.items()):
        points.sort()
        cells, seconds = zip(*points, strict=True)
        axes.plot(cells, seconds, marker="o", label=f"{solver} ({device})")
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlabel("Number of cells")
    axes.set_ylabel("Mean wall time [s]")
    axes.set_title("motorBike: cells vs time")
    axes.grid(True, which="both", alpha=0.3)
    if series:
        axes.legend()
    figure.tight_layout()
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(png_path, dpi=150)
