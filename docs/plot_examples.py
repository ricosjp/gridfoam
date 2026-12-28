"""Render the example pages from saved outputs without launching a solver.

Run ``uv run python docs/plot_examples.py cavity`` from the repository root
after running the corresponding example. Use --help for other cases.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle
from scipy.spatial import cKDTree

from gridfoam.io.snapshot import (
    FieldSnapshot,
    read_field_snapshot,
    read_snapshot_series,
)
from gridfoam.meta.config.control import OutputConfig

_EXAMPLES = Path("examples")
_DEST = Path("docs/source/_static/examples")


def _save(figure: Figure, name: str) -> None:
    figure.savefig(_DEST / f"{name}.png", dpi=150)
    plt.close(figure)


def _read(folder: Path, index: int | None = None) -> tuple[FieldSnapshot, Path]:
    directory = folder / "outputs/snapshots"
    name = folder.parent.name if folder.name == "gridfoam" else folder.name
    output = OutputConfig(output_dir=directory.parent, base_name=name)
    series = read_snapshot_series(output)
    if not series or (
        index is not None and index not in {r.index for r in series}
    ):
        raise ValueError(f"Missing snapshot for {name}. Run the example first.")
    if index is None:
        index = series[-1].index
    fields = read_field_snapshot(directory / f"fields_{index:06d}.npz")
    print(folder, fields.record)
    return fields, directory / f"grid_{fields.record.grid_id:06d}.npz"


def _cavity(case: str) -> None:
    fields, grid = _read(_EXAMPLES / case / "gridfoam")
    with np.load(grid) as data:
        centers = data["cell_centers"]
    x, y = np.unique(centers[:, 0]), np.unique(centers[:, 1])
    order = np.lexsort((centers[:, 0], centers[:, 1])).reshape(len(y), len(x))
    u, v = fields.cells["U"].values[order, :2].transpose(2, 0, 1)
    figure, axis = plt.subplots(figsize=(5.4, 4.4), layout="constrained")
    if case == "cavity":
        image = axis.pcolormesh(x, y, np.hypot(u, v), cmap="viridis", vmin=0)
        label = "Speed (m/s)"
        title = f"Lid-driven cavity   ·   t = {fields.record.time:g} s"
    else:
        image = axis.pcolormesh(
            x,
            y,
            fields.cells["T"].values[order],
            cmap="inferno",
            vmin=0,
            vmax=1,
        )
        label = "Temperature T"
        title = f"Natural convection   ·   iteration {fields.record.index}"
    axis.streamplot(x, y, u, v, color="white", density=0.8, linewidth=0.9)
    axis.set(xlabel="x", ylabel="y", aspect="equal", title=title)
    figure.colorbar(image, ax=axis, label=label)
    _save(figure, case)


def _cylinder() -> None:
    folder = _EXAMPLES / "cylinder/gridfoam"
    fields, grid = _read(folder)
    with np.load(grid) as data:
        x, y, z = data["cell_centers"].T
    # The level-2 box is uniform. Use the plane immediately above z = 0.
    plane = (abs(x - 2) < 4) & (abs(y) < 2) & (z == min(z[z > 0]))
    order = np.lexsort((x[plane], y[plane]))
    xx, yy = np.unique(x[plane]), np.unique(y[plane])
    u, v = (
        fields.cells["U"]
        .values[plane, :2][order]
        .T.reshape(2, len(yy), len(xx))
    )
    curl = np.gradient(v, xx, axis=1) - np.gradient(u, yy, axis=0)
    figure, (wake, lift) = plt.subplots(
        2, 1, figsize=(7.6, 5.6), height_ratios=[2.2, 1], layout="constrained"
    )
    image = wake.pcolormesh(xx, yy, curl, cmap="RdBu_r", vmin=-2, vmax=2)
    wake.add_patch(
        Circle((0, 0.6), 0.5, facecolor="white", edgecolor="#233d53")
    )
    wake.set(
        xlabel="x / D",
        ylabel="y / D",
        aspect="equal",
        title=f"Near wake   ·   t = {fields.record.time:g} s",
    )
    figure.colorbar(image, ax=wake, label="Vorticity ωz (1/s)", extend="both")
    forces = np.genfromtxt(
        folder / "outputs/coefficients.csv", delimiter=",", names=True
    )
    lift.plot(forces["time"], forces["Cl"], color="#135da1")
    lift.set(
        xlabel="Time (s)",
        ylabel="Lift coefficient",
        xlim=(0, fields.record.time),
    )
    lift.axhline(0, color="0.45", lw=0.7)
    _save(figure, "cylinder")


def _ahmed() -> None:
    fields, grid = _read(_EXAMPLES / "ahmed_body_rans/gridfoam")
    with np.load(grid) as data:
        tree = cKDTree(data["cell_centers"])
    x, z = np.meshgrid(np.linspace(-0.5, 2, 500), np.linspace(0, 0.75, 150))
    _, near = tree.query(np.stack([x, np.zeros_like(x), z], axis=-1))
    surface = pv.read(_EXAMPLES / "ahmed_body/data/ahmed_25deg_m.stl")
    cut = surface.slice(normal="y", origin=(0, 0, 0)).strip()
    outline = cut.points[cut.lines[1:]]
    figure, axes = plt.subplots(
        2, 1, figsize=(8, 5.5), layout="constrained", sharex=True
    )
    for axis, values, label, low, high in (
        (
            axes[0],
            fields.cells["U"].values[near, 0] / 40,
            "Streamwise velocity  Ux / U∞",
            -0.5,
            1.5,
        ),
        (
            axes[1],
            fields.cells["p"].values[near] / 800,
            "Pressure  p / (½ U∞²)",
            -1,
            1,
        ),
    ):
        image = axis.pcolormesh(
            x, z, values, cmap="RdBu_r", vmin=low, vmax=high
        )
        axis.fill(outline[:, 0], outline[:, 2], color="white", ec="#233d53")
        axis.set(aspect="equal", ylabel="z (m)", title=label)
        figure.colorbar(image, ax=axis, extend="both")
    axes[1].set_xlabel("x (m)")
    _save(figure, "ahmed_body_rans")


def _motion() -> None:
    figure, axes = plt.subplots(
        1, 2, figsize=(8, 3.8), sharey=True, layout="constrained"
    )
    for axis, index in zip(axes, [5, 20], strict=True):
        fields, grid = _read(_EXAMPLES / "dynamic_motions/remesh", index)
        with np.load(grid) as data:
            centers = data["cell_centers"][:, :2]
            sizes = data["cell_sizes"][:, :2]
            levels = data["cell_levels"]
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * 0.5
        polygons = centers[:, None, :] + sizes[:, None, :] * corners
        axis.add_collection(
            PolyCollection(
                polygons,
                array=levels,
                cmap="Blues",
                clim=(0, 4),
                edgecolors="#486782",
                linewidth=0.4,
            )
        )
        t = fields.record.time
        axis.add_patch(
            Rectangle(
                (0.4 + 1.5 * t, 0.4), 0.2, 0.2, fc="#efae48", ec="#704b22"
            )
        )
        axis.set(
            aspect="equal",
            xlim=(0, 1.25),
            ylim=(0, 1),
            xlabel="x",
            title=f"t = {t:.2f} s",
        )
    axes[0].set_ylabel("y")
    _save(figure, "remesh")


def main() -> None:
    """Build a single figure from the matching case on disk."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case",
        choices=[
            "cavity",
            "heated_cavity",
            "cylinder",
            "ahmed_body_rans",
            "remesh",
            "lid_velocity",
        ],
    )
    _DEST.mkdir(parents=True, exist_ok=True)
    match parser.parse_args().case:
        case "cylinder":
            _cylinder()
        case "ahmed_body_rans":
            _ahmed()
        case "remesh":
            _motion()
        case "lid_velocity":
            shutil.copyfile(
                _EXAMPLES / "optimize/lid_velocity/plots/history.png",
                _DEST / "lid_velocity.png",
            )
        case name:
            _cavity(name)


if __name__ == "__main__":
    main()
