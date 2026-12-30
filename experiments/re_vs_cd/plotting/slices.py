"""Show native mesh cuts and compare 3D fields on a common plane."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from experiments.utils.slices import (
    Bounds,
    gridfoam_fluid,
    probe_plane,
)
from experiments.utils.slices import (
    cut as _cut,
)
from experiments.utils.slices import (
    gridfoam_samples as _gridfoam_samples,
)
from experiments.utils.slices import (
    point_fields as _point_fields,
)
from matplotlib.collections import PolyCollection
from matplotlib.colors import PowerNorm
from matplotlib.patches import Circle, Rectangle

from .drag import SHAPES


def _find_final_openfoam_time(case_dir: Path) -> float:
    times = []
    for path in case_dir.iterdir():
        if path.is_dir():
            try:
                time = float(path.name)
            except ValueError:
                continue
            if time > 0:
                times.append(time)
    if not times:
        raise FileNotFoundError(f"No saved OpenFOAM times in {case_dir}")
    return max(times)


def _volumes(
    group: dict[str, dict],
) -> tuple[pv.DataSet, pv.DataSet, float | None]:
    gf = group["gridfoam"]
    samples = _gridfoam_samples(gf["path"], gf["shape"])
    if not samples:
        raise ValueError(f"No cell datasets in {gf['path']}")
    case = group["openfoam"]["path"]
    time = _find_final_openfoam_time(case)
    last = max(samples)
    if gf["mode"] == "PIMPLE" and not np.isclose(last, time):
        raise ValueError(f"Different final snapshot times: {last} and {time}")
    marker = case / "case.foam"
    if not marker.exists():
        marker.touch()
    reader = pv.OpenFOAMReader(str(marker))
    reader.set_active_time_value(time)
    # Keep the reader's boundary-aware vertex values for interpolation.
    reader.cell_to_point_creation = True
    left = pv.read(samples[last])
    right = reader.read()["internalMesh"]
    if not isinstance(left, pv.DataSet) or not isinstance(right, pv.DataSet):
        raise ValueError("Missing volume mesh")
    return left, right, last if gf["mode"] == "PIMPLE" else None


def _gridfoam_fluid(volume: pv.DataSet, shape: str) -> pv.UnstructuredGrid:
    """Exclude immersed cells before any cell values reach shared vertices."""
    x, y, z = volume.cell_centers().points.T
    if shape == "cube":
        solid = np.maximum.reduce([abs(x), abs(y), abs(z)]) < 0.5
    elif shape == "sphere":
        solid = x * x + y * y + z * z < 0.25
    else:
        solid = x * x + y * y < 0.25
    return gridfoam_fluid(volume, ~solid)


def _bounds(cuts: list[pv.PolyData], axis: int, full_domain: bool) -> Bounds:
    x0 = max(m.bounds[0] for m in cuts)
    x1 = min(m.bounds[1] for m in cuts)
    y0 = max(m.bounds[2 * axis] for m in cuts)
    y1 = min(m.bounds[2 * axis + 1] for m in cuts)
    if not full_domain:
        x0, x1 = max(x0, -2.0), min(x1, 6.0)
        y0, y1 = max(y0, -2.0), min(y1, 2.0)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("No overlap between the two meshes")
    return x0, x1, y0, y1


def _differences(
    fields: tuple[pv.DataSet, pv.DataSet],
    axis: int,
    bounds: Bounds,
    circular: bool,
) -> dict[str, np.ndarray]:
    """Interpolate both 3D fields at the same pixel centers in the fluid."""
    plane = "xy" if axis == 1 else "xz"
    x, y, left, right, valid = probe_plane(fields, plane, bounds)
    # Clip the nominal body as well as the two discrete boundaries.
    solid = (
        x * x + y * y <= 0.25 if circular else np.maximum(abs(x), abs(y)) <= 0.5
    )
    valid &= ~solid.ravel()
    if not valid.any():
        raise ValueError("No shared fluid cells in this cut")
    # Take magnitudes after interpolating the velocity components.
    speed = np.linalg.norm(left["U"], axis=1) - np.linalg.norm(
        right["U"], axis=1
    )
    pressure = left["p"] - right["p"]
    return {
        "speed": np.where(valid, np.abs(speed), np.nan).reshape(x.shape),
        "p": np.where(valid, np.abs(pressure), np.nan).reshape(x.shape),
    }


def _draw(
    cuts: list[pv.PolyData],
    fields: tuple[pv.DataSet, pv.DataSet],
    group: dict[str, dict],
    plane: str,
    path: Path,
    *,
    time: float | None,
    show_edges: bool,
    full_domain: bool,
) -> None:
    row = group["gridfoam"]
    axis = 1 if plane == "xy" else 2
    bounds = _bounds(cuts, axis, full_domain)
    circular = row["shape"] == "sphere" or (
        row["shape"] == "cylinder" and plane == "xy"
    )
    differences = _differences(fields, axis, bounds, circular)
    polygons = []
    for mesh in cuts:
        xy = mesh.points[:, [0, axis]]
        polygons.append([xy[face] for face in mesh.irregular_faces])

    x0, x1, y0, y1 = bounds
    height = 3.2 + 9 * (y1 - y0) / (x1 - x0)
    fig, axes = plt.subplots(2, 3, figsize=(15, height), layout="constrained")
    for i, (key, title, cmap) in enumerate(
        (
            ("speed", "Speed |U|", "viridis"),
            ("p", "Pressure p", "RdBu_r"),
        )
    ):
        limit = max(float(np.max(np.abs(m.cell_data[key]))) for m in cuts) or 1
        for col, label in enumerate(("gridfoam", "OpenFOAM")):
            ax = axes[i, col]
            cells = PolyCollection(
                polygons[col],
                array=cuts[col].cell_data[key],
                cmap=cmap,
                edgecolors=(0.08, 0.12, 0.2, 0.35) if show_edges else "none",
                linewidths=0.3,
                antialiaseds=show_edges,
            )
            cells.set_clim(-limit if key == "p" else 0, limit)
            ax.add_collection(cells)
            ax.set_title(f"{label}   /   {title}", loc="left", fontsize=11)
        peak = float(np.nanmax(differences[key])) or 1
        delta = axes[i, 2].imshow(
            differences[key],
            extent=bounds,
            origin="lower",
            interpolation="nearest",
            cmap="magma",
            norm=PowerNorm(0.5, vmin=0, vmax=peak),
        )
        axes[i, 2].set_title(
            f"Absolute difference (3D interpolation)   /   {title}",
            loc="left",
            fontsize=10,
        )
        for j, ax in enumerate(axes[i]):
            body = (
                Circle((0, 0), 0.5)
                if circular
                else Rectangle((-0.5, -0.5), 1, 1)
            )
            body.set(facecolor="white", edgecolor="#263947", linewidth=0.7)
            ax.add_patch(body)
            ax.set(
                xlim=(x0, x1),
                ylim=(y0, y1),
                aspect="equal",
                xlabel="x / D",
                ylabel=f"{plane[1]} / D",
            )
            ax.tick_params(labelsize=8)
            bar = fig.colorbar(
                delta if j == 2 else ax.collections[0],
                ax=ax,
                location="bottom",
                fraction=0.12 if height < 5 else 0.05,
                pad=0.05,
                aspect=35,
            )
            bar.ax.tick_params(labelsize=8)
            if j == 2:
                ticks = [peak * (i / 4) ** 2 for i in range(5)]
                bar.set_ticks(ticks, labels=[f"{v:.3g}" for v in ticks])
    snapshot = f"Final {plane.upper()} slice"
    if time is not None:
        snapshot = f"Instantaneous {plane.upper()} slice at t = {time:g}"
    if any(r["cd"] is None for r in group.values()):
        snapshot += "    ·    Cd comparison incomplete"
    fig.suptitle(
        f"{SHAPES[row['shape']]}   /   Re {row['re']:g}   /   {row['mesh']}"
        f"     ·     {snapshot}",
        color="#173649",
        weight="bold",
        fontsize=14,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot(
    folder: Path,
    group: dict[str, dict],
    planes: list[str],
    *,
    show_edges: bool = False,
    full_domain: bool = False,
    save_slices: bool = False,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    left, right, time = _volumes(group)
    row = group["gridfoam"]
    left = _gridfoam_fluid(left, row["shape"])
    fields = _point_fields(left), _point_fields(right)
    for plane in dict.fromkeys(planes):
        cuts = [_cut(m, plane) for m in (left, right)]
        stem = f"{row['shape']}_re_{row['re']:g}_{plane}"
        if save_slices:
            for solver, mesh in zip(
                ("gridfoam", "openfoam"), cuts, strict=True
            ):
                mesh.save(folder / f"{stem}_{solver}.vtp")
        _draw(
            cuts,
            fields,
            group,
            plane,
            folder / f"{stem}.png",
            time=time,
            show_edges=show_edges,
            full_domain=full_domain,
        )
