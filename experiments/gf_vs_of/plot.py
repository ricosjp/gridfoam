"""Plot native mesh cuts, differences and analytical profiles."""

import argparse
import csv
import gc
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from experiments.utils.slices import PLANE_AXES, Bounds, cut, point_fields
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import AsinhNorm, LogNorm, Normalize, PowerNorm

from .cases import EXAMPLES, SOLVERS, Case, mesh_status, selected, selection
from .comparison import bounds, differences, snapshots, volume

LABELS = {
    "U": "Speed |U| [m/s]",
    "vector": "Velocity difference |ΔU| [m/s]",
    "angle": "Velocity angle [°]",
    "p": "p [m²/s²]",
    "p_rgh": "p_rgh [m²/s²]",
    "T": "Temperature [K]",
    "k": "k [m²/s²]",
    "omega": "ω [1/s]",
    "nut": "νₜ [m²/s]",
}
SOLVER_LABELS = ("gridfoam", "OpenFOAM")


def summary(values: np.ndarray) -> dict:
    valid = values[np.isfinite(values)]
    return {
        "valid": valid.size,
        "total": values.size,
        "mae": valid.mean() if valid.size else None,
        "rmse": np.sqrt(np.mean(valid**2)) if valid.size else None,
        "max_abs": valid.max() if valid.size else None,
    }


def draw(
    case: Case,
    plane: str,
    extent: Bounds,
    cuts: list[pv.PolyData],
    errors: dict[str, np.ndarray],
    title: str,
    folder: Path,
    show_edges: bool,
) -> None:
    x0, x1, y0, y1 = extent
    i, j, _ = PLANE_AXES[plane]
    polygons = []
    visible = []
    for mesh in cuts:
        coords = mesh.points[:, [i, j]]
        polygons.append([coords[face] for face in mesh.irregular_faces])
        x, y = mesh.cell_centers().points[:, [i, j]].T
        visible.append((x0 <= x) & (x <= x1) & (y0 <= y) & (y <= y1))

    def panel(
        ax: Axes,
        col: int,
        values: np.ndarray,
        caption: str,
        norm: Normalize,
        cmap: str,
    ) -> None:
        if values.ndim == 2:
            artist = ax.imshow(
                values,
                origin="lower",
                extent=extent,
                interpolation="nearest",
                norm=norm,
                cmap=cmap,
            )
        else:
            edges = show_edges and col < 2
            artist = PolyCollection(
                polygons[col if col < 2 else 0],
                array=np.ma.masked_invalid(values),
                cmap=cmap,
                norm=norm,
                edgecolors=(0.08, 0.12, 0.2, 0.4) if edges else "none",
                linewidths=0.28,
                antialiaseds=edges,
            )
            ax.add_collection(artist)
        if case.name == "cavity_with_baffle" and plane == "xy":
            ax.plot([0.05, 0.05], [0, 0.05], color="white", lw=3)
            ax.plot([0.05, 0.05], [0, 0.05], color="black", lw=1.5)
        ax.set(
            xlim=(x0, x1),
            ylim=(y0, y1),
            aspect="equal",
            xlabel=f"{plane[0]} [m]",
            ylabel=f"{plane[1]} [m]",
        )
        ax.tick_params(labelsize=8)
        ax.set_title(caption, fontsize=10)
        bar = fig.colorbar(
            artist,
            ax=ax,
            location="bottom",
            fraction=0.07,
            pad=0.045,
            aspect=32,
        )
        bar.ax.tick_params(labelsize=8)
        if isinstance(norm, AsinhNorm):
            ticks = list(norm.inverse(np.linspace(0, 1, 7)))
            bar.set_ticks(ticks, labels=[f"{v:.3g}" for v in ticks])
        if isinstance(norm, PowerNorm) and norm.vmax is not None:
            ticks = [norm.vmax * (k / 4) ** 2 for k in range(5)]
            bar.set_ticks(ticks, labels=[f"{v:.3g}" for v in ticks])

    def error_panel(ax: Axes, key: str, caption: str) -> None:
        values = errors[key]
        peak = float(np.nanmax(values, initial=0.0))
        if key == "T" and 0 < peak < 1e-14:
            caption = f"Max |ΔT| = {peak:.2g} K (roundoff)"
            peak = 1e-12
        if peak == 0.0:
            caption += (
                "  (zero)" if np.isfinite(values).any() else "  (undefined)"
            )
        panel(
            ax,
            2,
            values,
            caption,
            PowerNorm(0.5, vmin=0, vmax=peak or 1),
            "magma",
        )

    rows = len(case.fields)
    height = 1.5 + 4.2 * (y1 - y0) / (x1 - x0)
    size = (9, 5.8) if case.name == "conduction" else (15, rows * height + 0.55)
    fig, axes = plt.subplots(
        rows, 3, squeeze=False, figsize=size, layout="constrained"
    )
    for i, key in enumerate(case.fields):
        name = "speed" if key == "U" else key
        values = [m.cell_data[name] for m in cuts]
        shown = np.concatenate(
            [v[mask] for v, mask in zip(values, visible, strict=True)]
        )
        peak = float(np.abs(shown).max()) or 1
        pressure = key in ("p", "p_rgh")
        label = LABELS[key]
        if pressure and case.closed:
            label = f"{key} − mean [m²/s²]"
        norm = Normalize(-peak if pressure else 0, peak)
        if pressure and case.external:
            # Show the wake without clipping pressure extrema.
            norm = AsinhNorm(linear_width=0.02 * peak, vmin=-peak, vmax=peak)
        if key == "omega" and 0 < shown.min() < peak:
            norm = LogNorm(float(shown.min()), peak)
        for col, solver in enumerate(SOLVER_LABELS):
            panel(
                axes[i, col],
                col,
                values[col],
                f"{solver}   /   {label}",
                norm,
                "RdBu_r" if pressure else "viridis",
            )
        error_panel(axes[i, 2], key, f"Absolute difference   /   {label}")
    fig.suptitle(title, color="#173649", weight="bold", fontsize=12)
    fig.savefig(folder / f"{plane}.png", dpi=155)
    plt.close(fig)
    if "U" in case.fields:
        fig, pair = plt.subplots(
            1, 2, figsize=(12, height + 1), layout="constrained"
        )
        for ax, key in zip(pair, ("vector", "angle"), strict=True):
            error_panel(ax, key, LABELS[key])
        fig.suptitle(title, color="#173649", weight="bold", fontsize=12)
        fig.savefig(folder / f"{plane}_velocity.png", dpi=155)
        plt.close(fig)


def channel_velocity(y: np.ndarray, time: float) -> np.ndarray:
    """Startup of planar Poiseuille flow from rest under a pressure drop."""
    height, nu, gradient = 8.0, 0.1, 2.0 / 20.0
    wave = np.arange(1, 200, 2)[:, None] * np.pi / height
    decay = np.sin(wave * y) * np.exp(-nu * wave**2 * time) / wave**3
    return (
        gradient / nu * (y * (height - y) / 2 - 4 * decay.sum(axis=0) / height)
    )


def profile(
    case: Case, cuts: list[pv.PolyData], time: float, title: str, folder: Path
) -> None:
    channel = case.name == "hagen_poiseuille"
    label = "Streamwise velocity [m/s]" if channel else "Temperature [K]"
    grid = np.linspace(0, 8 if channel else 1, 301)
    fig, (ax, diff) = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    ax.plot(
        channel_velocity(grid, time) if channel else grid,
        grid,
        color="#183947",
        label="Analytical",
    )
    diff.axvline(0, color="#acb8c4")
    for mesh, solver, marker in zip(
        cuts, SOLVER_LABELS, ("o", "x"), strict=True
    ):
        x, y = mesh.cell_centers().points[:, :2].T
        # Average the two columns adjacent to the channel midsection.
        if channel:
            middle = np.isclose(abs(x - 10), abs(x - 10).min())
            levels = np.unique(y[middle])
            u = mesh.cell_data["U"][:, 0]
            values = np.array(
                [u[middle & (y == level)].mean() for level in levels]
            )
            exact = channel_velocity(levels, time)
        else:
            levels = y
            values = mesh.cell_data["T"]
            exact = levels
        ax.plot(values, levels, marker, fillstyle="none", label=solver)
        diff.plot(
            values - exact, levels, marker, fillstyle="none", label=solver
        )
    for axis, name in (
        (ax, label),
        (diff, f"Computed − analytical   /   {label}"),
    ):
        axis.set(xlabel=name, ylabel="y [m]")
        axis.ticklabel_format(axis="x", useOffset=False)
        axis.legend()
        axis.grid(alpha=0.2)
    fig.suptitle(title, color="#173649", weight="bold")
    fig.savefig(folder / "profile.png", dpi=155)
    plt.close(fig)


def result_folder(case: Case, solver: str, args: argparse.Namespace) -> Path:
    """Prefer completed runs. A disabled solver may use its saved example."""
    target = args.output / "runs" / case.name / solver
    if args.from_examples or (
        not getattr(case, solver) and not target.exists()
    ):
        return EXAMPLES / case.name / solver
    # Older runs used the input digest as their completion marker.
    if not any(
        (target / marker).is_file()
        for marker in ("completed", "completed.sha256")
    ):
        raise FileNotFoundError(
            f"{case.name}: no completed {solver} run at {target}"
        )
    return target


def plot(case: Case, args: argparse.Namespace) -> None:
    sources = {s: result_folder(case, s, args) for s in SOLVERS}
    saved = [
        s for s, path in sources.items() if path == EXAMPLES / case.name / s
    ]
    folder = args.output / "plots"
    if len(saved) == 2:
        folder /= "examples"
    elif saved:
        folder /= "mixed"
    folder /= case.name
    if args.time is not None:
        folder /= f"t_{args.time:g}"
    if args.full_domain and (case.window or case.height):
        folder /= "full"
    samples = snapshots(
        case, sources["gridfoam"], sources["openfoam"], args.time
    )
    a, b = (s[0] for s in samples)
    description = f"iterations {a:g} / {b:g}" if case.steady else f"t = {a:g} s"
    if len(saved) == 2:
        description += "   ·   saved examples"
    elif saved:
        description += f"   ·   saved {saved[0]} example"
    quality = mesh_status(sources["openfoam"])
    if quality == "failed":
        description += "   ·   checkMesh failed"
    print(f"{case.name}   {description} -> {folder}", flush=True)
    gf = volume(case, samples[0], gridfoam=True)
    of = volume(case, samples[1], gridfoam=False)
    if not np.allclose(gf.bounds, of.bounds, atol=2e-4):
        raise ValueError(f"{case.name}: different domain bounds")
    fields = None
    method = "matched cells"
    if case.external:
        fields = point_fields(gf, case.fields), point_fields(of, case.fields)
        method = "3D interpolation"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for plane in case.slice_modes:
        cuts = [cut(m, plane, case.slice_origin) for m in (gf, of)]
        extent = bounds(case, plane, cuts, args.full_domain)
        errors = differences(case, plane, extent, cuts, fields)
        normal = PLANE_AXES[plane][2]
        position = f"{'xyz'[normal]} = {case.slice_origin[normal]:g} m"
        title = (
            f"{case.name}   /   {plane.upper()} at {position}"
            f"   ·   {description}   ·   {method}"
        )
        draw(case, plane, extent, cuts, errors, title, folder, args.show_edges)
        if plane == "xy" and (
            (case.name == "conduction" and "T" in case.fields)
            or (case.name == "hagen_poiseuille" and "U" in case.fields)
        ):
            profile(case, cuts, a, f"{case.name}   ·   {description}", folder)
        for key, values in errors.items():
            rows.append(
                {
                    "case": case.name,
                    "plane": plane,
                    "position_m": case.slice_origin[normal],
                    "saved_examples": ",".join(saved),
                    "method": method,
                    "check_mesh": quality,
                    "gridfoam": a,
                    "openfoam": b,
                    "coordinate": "iteration" if case.steady else "time_s",
                    "field": "speed" if key == "U" else key,
                    **summary(values),
                }
            )
    with (folder / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection(parser)
    parser.add_argument(
        "--from-examples",
        action="store_true",
        help="Read the existing example PVD and VTK series.",
    )
    parser.add_argument(
        "--time", type=float, help="Saved physical time for transient cases."
    )
    parser.add_argument("--full-domain", action="store_true")
    parser.add_argument("--show-edges", action="store_true")
    args = parser.parse_args()
    for case in selected(args):
        plot(case, args)
        gc.collect()


if __name__ == "__main__":
    main()
