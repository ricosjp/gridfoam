from __future__ import annotations

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
from enum import StrEnum
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pyvista as pv
import yaml
from pydantic import BaseModel, ConfigDict

PARAMETERS_PATH = Path("experiments/gf_vs_of/parameters.yml")
FAST_CMAP_PATH: Path = Path("experiments/utils/fast.json")


def _paraview_preset_to_cmap() -> mcolors.LinearSegmentedColormap:
    with open(FAST_CMAP_PATH) as f:
        presets = json.load(f)
    preset = presets[0] if isinstance(presets, list) else presets
    rgb = np.array(preset["RGBPoints"]).reshape(-1, 4)

    x = rgb[:, 0]
    colors = rgb[:, 1:4]
    name = preset["Name"]

    return mcolors.LinearSegmentedColormap.from_list(
        name, list(zip(x, colors, strict=True))
    )


FAST_CMAP = _paraview_preset_to_cmap()
EDGE_COLOR = "black"
EDGE_LINE_WIDTH = 0.1
EDGE_OPACITY = 0.08


class SliceMode(StrEnum):
    XY = "xy"
    XZ = "xz"
    YZ = "yz"


class CaseConfig(BaseModel):
    name: str
    slice_modes: list[SliceMode]
    slice_origin: list[float]
    openfoam: bool
    gridfoam: bool

    def get_slice_normal(self, mode: SliceMode) -> list[float]:
        match mode:
            case SliceMode.XY:
                return [0.0, 0.0, 1.0]
            case SliceMode.XZ:
                return [0.0, 1.0, 0.0]
            case SliceMode.YZ:
                return [1.0, 0.0, 0.0]

    def get_case_dir(self) -> Path:
        return Path("examples") / self.name

    def get_gridfoam_case_dir(self) -> Path:
        return self.get_case_dir() / "gridfoam"

    def get_openfoam_case_dir(self) -> Path:
        return self.get_case_dir() / "openfoam"


class ExperimentParameters(BaseModel):
    case: list[CaseConfig]


class PlotItem(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    cmap: str | mcolors.LinearSegmentedColormap


class PlotRow(BaseModel):
    ref_field: PlotItem
    our_field: PlotItem
    err_mag_field: PlotItem
    err_theta_field: PlotItem | None = None


def load_experiment_parameters(yaml_path: Path) -> ExperimentParameters:
    with yaml_path.open() as f:
        return ExperimentParameters.model_validate(yaml.safe_load(f))


def rename_fields(mesh: pv.DataSet, prefix: str) -> None:
    """Prefix all point/cell data arrays to avoid name collisions."""
    for data in (mesh.point_data, mesh.cell_data):
        for name in list(data.keys()):
            data[f"{prefix}{name}"] = data.pop(name)


def map_fields(source: pv.DataSet, target: pv.DataSet) -> None:
    """Interpolate source fields onto target cell centers."""
    probed = target.cell_centers().sample(source)
    for name in source.cell_data.keys():
        if name in probed.point_data:
            target.cell_data[name] = np.asarray(probed.point_data[name])


def slice_mesh(
    mesh: pv.DataSet,
    origin: list[float],
    normal: list[float],
) -> pv.DataSet:
    """Slice a volume mesh and return a mesh with cell data preserved."""
    sliced = mesh.slice(normal=normal, origin=origin)
    if sliced.n_cells == 0:
        msg = (
            f"Slice produced an empty mesh for origin={origin}, normal={normal}"
        )
        raise ValueError(msg)
    assert isinstance(sliced, pv.DataSet)
    return sliced


def _plot_scalars(mesh: pv.DataSet, field_name: str) -> np.ndarray:
    values = np.asarray(mesh.cell_data[field_name])
    if values.ndim == 2 and values.shape[1] > 1:
        return np.linalg.norm(values, axis=1)
    return values.reshape(-1)


def _field_clim(
    mesh: pv.DataSet,
    field_name: str,
) -> tuple[float, float]:
    values = _plot_scalars(mesh, field_name)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError(f"Field {field_name!r} has no finite values.")
    vmin = float(np.min(finite))
    vmax = float(np.max(finite))
    if np.isclose(vmin, vmax):
        pad = 1.0 if np.isclose(vmin, 0.0) else abs(vmin) * 0.05
        return vmin - pad, vmax + pad
    return vmin, vmax


def set_view_mode(pl: pv.Plotter, mode: SliceMode) -> None:
    match mode:
        case SliceMode.XY:
            pl.renderer.view_xy()
        case SliceMode.XZ:
            pl.renderer.view_xz()
        case SliceMode.YZ:
            pl.renderer.view_yz()


def plot(
    slice_mode: SliceMode,
    sliced_mesh: pv.DataSet,
    plot_context: list[PlotRow],
    output_path: Path,
) -> Path:
    """Plot reference, gridfoam, and error fields for each quantity."""
    n_rows = len(plot_context)
    n_cols = max(3 + (row.err_theta_field is not None) for row in plot_context)

    pv.OFF_SCREEN = True
    plotter = pv.Plotter(
        off_screen=True,
        shape=(n_rows, n_cols),
        window_size=[450 * n_cols, 380 * n_rows],
    )
    plotter.renderer.enable_parallel_projection()
    plotter.renderer.add_axes()
    set_view_mode(plotter, slice_mode)
    plotter.link_views()

    for row_idx, row in enumerate(plot_context):
        ref_clim = _field_clim(sliced_mesh, row.ref_field.name)
        our_clim = _field_clim(sliced_mesh, row.our_field.name)
        shared_clim = (
            min(ref_clim[0], our_clim[0]),
            max(ref_clim[1], our_clim[1]),
        )
        panels: list[tuple[int, PlotItem, tuple[float, float], str]] = [
            (0, row.ref_field, shared_clim, row.ref_field.name),
            (1, row.our_field, shared_clim, row.our_field.name),
            (
                2,
                row.err_mag_field,
                _field_clim(sliced_mesh, row.err_mag_field.name),
                row.err_mag_field.name,
            ),
        ]
        if row.err_theta_field is not None:
            panels.append(
                (
                    3,
                    row.err_theta_field,
                    (0.0, 180.0),
                    row.err_theta_field.name,
                )
            )

        for col_idx, item, clim, title in panels:
            plotter.subplot(row_idx, col_idx)
            # Pass scalar arrays explicitly.  Reusing one DataSet across
            # subplots makes VTK active-scalars bleed (e.g. of_p renders
            # of_pAbs), which disagrees with err_* computed from cell_data.
            values = np.asarray(sliced_mesh.cell_data[item.name])
            plotter.add_mesh(
                sliced_mesh.copy(deep=True),
                scalars=values,
                cmap=item.cmap,
                clim=clim,
                show_edges=True,
                edge_color=EDGE_COLOR,
                line_width=EDGE_LINE_WIDTH,
                edge_opacity=EDGE_OPACITY,
                scalar_bar_args={"title": title},
            )
            plotter.add_text(title, font_size=10)

    output_file = output_path.with_suffix(".png")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plotter.renderer.reset_camera(bounds=sliced_mesh.bounds)
    plotter.screenshot(str(output_file))
    plotter.close()
    return output_file


def load_openfoam_mesh(cfg: CaseConfig) -> pv.DataSet:
    vtk_dir = cfg.get_openfoam_case_dir() / "VTK"
    vtus = sorted(vtk_dir.rglob("internal.vtu"))
    if not vtus:
        msg = f"No internal.vtu found in {vtk_dir}"
        raise FileNotFoundError(msg)
    pvmesh = pv.read(vtus[-1])
    assert isinstance(pvmesh, pv.DataSet)
    return pvmesh


def load_gridfoam_mesh(cfg: CaseConfig) -> pv.DataSet:
    vtu_dir = cfg.get_gridfoam_case_dir() / "outputs"
    collection = vtu_dir / f"{cfg.name}_cells.pvd"
    entries = ET.parse(collection).findall(".//DataSet")
    if not entries:
        raise ValueError(f"No cell datasets in {collection}")
    pvmesh = pv.read(vtu_dir / entries[-1].attrib["file"])
    assert isinstance(pvmesh, pv.DataSet)
    return pvmesh


def _align_pressure_fields(mesh: pv.DataSet) -> None:
    """Pair Boussinesq pressures so ``*_p`` is the solved field.

    OpenFOAM writes absolute ``p`` and solved ``p_rgh``.  gridfoam writes
    its configured pressure field (``p`` or ``p_rgh``). Compare reduced
    pressure when available on both sides.
    """
    if "gf_p_rgh" in mesh.cell_data:
        mesh.cell_data["gf_p"] = np.asarray(mesh.cell_data["gf_p_rgh"])
    if "of_p_rgh" not in mesh.cell_data:
        return
    if "of_p" in mesh.cell_data:
        mesh.cell_data["of_pAbs"] = np.asarray(mesh.cell_data["of_p"])
    mesh.cell_data["of_p"] = np.asarray(mesh.cell_data["of_p_rgh"])


def _has_pair(mesh: pv.DataSet, name: str) -> bool:
    return f"gf_{name}" in mesh.cell_data and f"of_{name}" in mesh.cell_data


def _vector_plot_row(mesh: pv.DataSet, name: str) -> PlotRow:
    """Magnitude / angle error row for a shared vector field."""
    gf = np.asarray(mesh.cell_data[f"gf_{name}"])
    of = np.asarray(mesh.cell_data[f"of_{name}"])
    gf_mag = np.linalg.norm(gf, ord=2, axis=1)
    of_mag = np.linalg.norm(of, ord=2, axis=1)
    err_mag = np.abs(gf_mag - of_mag)
    mesh.cell_data[f"err_mag_{name}"] = err_mag

    denom = gf_mag * of_mag
    mask = denom > 0.0
    # Direction is undefined if either velocity vanishes.
    cos_theta = np.full_like(denom, np.nan)
    cos_theta[mask] = np.sum(gf[mask] * of[mask], axis=1) / denom[mask]
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    err_theta = np.rad2deg(np.arccos(cos_theta))
    mesh.cell_data[f"err_theta_{name}"] = err_theta

    return PlotRow(
        ref_field=PlotItem(name=f"of_{name}", cmap=FAST_CMAP),
        our_field=PlotItem(name=f"gf_{name}", cmap=FAST_CMAP),
        err_mag_field=PlotItem(name=f"err_mag_{name}", cmap="magma"),
        err_theta_field=PlotItem(name=f"err_theta_{name}", cmap="coolwarm"),
    )


def _scalar_plot_row(
    mesh: pv.DataSet, name: str, *, cmap: str | mcolors.Colormap = "coolwarm"
) -> PlotRow:
    """Absolute-error row for a shared scalar field."""
    gf = np.asarray(mesh.cell_data[f"gf_{name}"]).reshape(-1)
    of = np.asarray(mesh.cell_data[f"of_{name}"]).reshape(-1)
    err = np.abs(gf - of)
    mesh.cell_data[f"err_{name}"] = err
    return PlotRow(
        ref_field=PlotItem(name=f"of_{name}", cmap=cmap),
        our_field=PlotItem(name=f"gf_{name}", cmap=cmap),
        err_mag_field=PlotItem(name=f"err_{name}", cmap="magma"),
        err_theta_field=None,
    )


def build_plot_context(mesh: pv.DataSet) -> list[PlotRow]:
    """Build comparison rows for fields common to both solvers."""
    rows: list[PlotRow] = []
    if _has_pair(mesh, "U"):
        rows.append(_vector_plot_row(mesh, "U"))
    if _has_pair(mesh, "p"):
        rows.append(_scalar_plot_row(mesh, "p"))
    if _has_pair(mesh, "pAbs"):
        rows.append(_scalar_plot_row(mesh, "pAbs"))
    if _has_pair(mesh, "T"):
        rows.append(_scalar_plot_row(mesh, "T"))
    for name in ("k", "tau", "epsilon", "nut", "nuEff", "nuTilda"):
        if _has_pair(mesh, name):
            rows.append(_scalar_plot_row(mesh, name, cmap=FAST_CMAP))
    if not rows:
        available = sorted(mesh.cell_data.keys())
        raise KeyError(
            "no shared fields to compare "
            "(need gf_/of_ pairs among U, p, T, k, tau, nut, ...); "
            f"available={available}"
        )
    return rows


def run_openfoam(of_dir: Path):
    subprocess.run(["./Allclean"], cwd=of_dir, check=True)
    subprocess.run(["./Allrun"], cwd=of_dir, check=True)


def run_gridfoam(gf_dir: Path):
    gridfoam_script = gf_dir / "run.py"
    if not gridfoam_script.is_file():
        msg = f"gridfoam script not found: {gridfoam_script}"
        raise FileNotFoundError(msg)
    subprocess.run(["uv", "run", "python", str(gridfoam_script)], check=True)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare gridfoam and OpenFOAM example outputs. "
            "Use --cases / --exclude to select a subset."
        )
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        metavar="NAME",
        help="Only run these case names (default: all in parameters.yml).",
    )
    parser.add_argument(
        "--exclude",
        nargs="+",
        metavar="NAME",
        default=[],
        help="Skip these case names (e.g. --exclude cylinder).",
    )
    return parser.parse_args(argv)


def select_cases(
    cases: list[CaseConfig],
    *,
    include: list[str] | None,
    exclude: list[str],
) -> list[CaseConfig]:
    """Filter cases by optional include and exclude name lists."""
    known = {case.name for case in cases}
    if include is not None:
        unknown = set(include) - known
        if unknown:
            raise SystemExit(
                f"unknown --cases: {sorted(unknown)}; known: {sorted(known)}"
            )
        wanted = set(include)
        cases = [case for case in cases if case.name in wanted]
    if exclude:
        unknown = set(exclude) - known
        if unknown:
            raise SystemExit(
                f"unknown --exclude: {sorted(unknown)}; known: {sorted(known)}"
            )
        skip = set(exclude)
        cases = [case for case in cases if case.name not in skip]
    if not cases:
        raise SystemExit("no cases left after --cases / --exclude")
    return cases


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    parameters = load_experiment_parameters(PARAMETERS_PATH)
    cases = select_cases(
        parameters.case, include=args.cases, exclude=args.exclude
    )

    for case_cfg in cases:
        if case_cfg.gridfoam:
            print(f"Running gridfoam for {case_cfg.name}")
            run_gridfoam(case_cfg.get_gridfoam_case_dir())
        if case_cfg.openfoam:
            print(f"Running openfoam for {case_cfg.name}")
            run_openfoam(case_cfg.get_openfoam_case_dir())
        if not case_cfg.gridfoam and not case_cfg.openfoam:
            print(f"Plotting {case_cfg.name} from existing outputs")

        # load gridfoam and openfoam meshes
        gridfoam_mesh = load_gridfoam_mesh(case_cfg)
        openfoam_mesh = load_openfoam_mesh(case_cfg)

        # Fields in openfoam_mesh are prefixed with "of_", and gridfoam_mesh
        # fields are prefixed with "gf_".
        rename_fields(gridfoam_mesh, "gf_")
        rename_fields(openfoam_mesh, "of_")
        _align_pressure_fields(openfoam_mesh)

        # map fields from gridfoam onto openfoam mesh
        map_fields(gridfoam_mesh, openfoam_mesh)

        # slice meshes at each slice mode
        for slice_mode in case_cfg.slice_modes:
            slice_normal = case_cfg.get_slice_normal(slice_mode)
            slice_origin = case_cfg.slice_origin
            sliced_mesh = slice_mesh(openfoam_mesh, slice_origin, slice_normal)

            plot_context = build_plot_context(sliced_mesh)
            output_path = case_cfg.get_case_dir() / "plots" / slice_mode.value
            output_file = plot(
                slice_mode=slice_mode,
                sliced_mesh=sliced_mesh,
                plot_context=plot_context,
                output_path=output_path,
            )
            print(f"Wrote {output_file}")

            for row in plot_context:
                err = np.asarray(
                    sliced_mesh.cell_data[row.err_mag_field.name]
                ).reshape(-1)
                print(
                    f"  {row.err_mag_field.name}: "
                    f"L1={np.linalg.norm(err, ord=1):.3e} "
                    f"L2={np.linalg.norm(err, ord=2):.3e} "
                    f"Linf={np.linalg.norm(err, ord=np.inf):.3e}"
                )


if __name__ == "__main__":
    main()
