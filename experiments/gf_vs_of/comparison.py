"""Match saved fields by physical time and coordinates before comparing."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pyvista as pv
from experiments.utils.slices import (
    PLANE_AXES,
    Bounds,
    gridfoam_fluid,
    gridfoam_samples,
    probe_plane,
)
from scipy.sparse import coo_matrix, csgraph
from scipy.spatial import cKDTree

from .cases import Case


def snapshots(
    case: Case, gridfoam: Path, openfoam: Path, time: float | None
) -> tuple[tuple[float, Path], tuple[float, Path]]:
    gf = gridfoam_samples(gridfoam / "outputs", case.name)
    vtk = openfoam / "VTK"
    series = json.loads((vtk / "openfoam.vtm.series").read_text())
    of = {float(row["time"]): vtk / row["name"] for row in series["files"]}
    if not gf or not of:
        raise ValueError(f"{case.name}: empty time series")
    if time is not None and case.steady:
        raise ValueError(f"{case.name}: --time requires a transient case")

    def choose(samples: dict[float, Path]) -> float:
        if time is None:
            return max(samples)
        for t in samples:
            if np.isclose(t, time, rtol=1e-7, atol=1e-10):
                return t
        raise ValueError(f"{case.name}: no snapshot at t={time}")

    a, b = choose(gf), choose(of)
    if not case.steady and not np.isclose(a, b, rtol=1e-7, atol=1e-10):
        raise ValueError(f"{case.name}: different final times {a} and {b}")
    internal = ET.parse(of[b]).find(".//DataSet[@name='internal']")
    if internal is None:
        raise ValueError(f"Missing internal volume in {of[b]}")
    return (a, gf[a]), (b, of[b].parent / internal.attrib["file"])


def inlet_fluid(mesh: pv.DataSet, snapshot: Path) -> np.ndarray:
    """Keep the external fluid connected to the upstream boundary."""
    with np.load(snapshot) as grid:
        centers = grid["cell_centers"]
        if len(centers) != mesh.n_cells or not np.allclose(
            centers, mesh.cell_centers().points
        ):
            raise ValueError(
                f"Grid and VTU cells do not correspond: {snapshot}"
            )
        free = ~grid["ap.is_immersed_face"].astype(bool)
        a = grid["internal_faces_owner"][free]
        b = grid["internal_faces_neighbour"][free]
    graph = coo_matrix(
        (np.ones(len(a), dtype=bool), (a, b)), shape=(mesh.n_cells,) * 2
    )
    _, labels = csgraph.connected_components(graph, directed=False)
    return labels == labels[centers[:, 0].argmin()]


def volume(
    case: Case, sample: tuple[float, Path], *, gridfoam: bool
) -> pv.DataSet:
    time, path = sample
    mesh = pv.read(path)
    if not isinstance(mesh, pv.DataSet) or not mesh.n_cells:
        raise ValueError(f"No volume cells in {path}")
    if "TimeValue" in mesh.field_data and not np.isclose(
        mesh.field_data["TimeValue"].item(), time, rtol=1e-7, atol=1e-10
    ):
        raise ValueError(f"TimeValue disagrees with the collection in {path}")
    if gridfoam and case.external:
        index = int(mesh.field_data["GridId"].item())
        snapshot = path.parent / "snapshots" / f"grid_{index:06d}.npz"
        mesh = gridfoam_fluid(mesh, inlet_fluid(mesh, snapshot))
    cells = mesh.cell_data
    if gridfoam and "p_rgh" in case.fields and "p_rgh" not in cells:
        # gridfoam writes the solved Boussinesq reduced pressure as p.
        cells["p_rgh"] = cells["p"]
    for name in case.fields:
        if name not in cells or not np.isfinite(cells[name]).all():
            raise ValueError(f"Missing or non-finite {name} in {path}")
        if case.closed and name in ("p", "p_rgh"):
            # All closed cases use uniform cells. Remove the arbitrary gauge.
            p = np.asarray(cells[name], dtype=float)
            cells[name] = p - p.mean()
    return mesh


def bounds(
    case: Case, plane: str, cuts: list[pv.PolyData], full_domain: bool
) -> Bounds:
    def limits(axis: int) -> tuple[float, float]:
        low = max(m.bounds[2 * axis] for m in cuts)
        high = min(m.bounds[2 * axis + 1] for m in cuts)
        if not full_domain:
            if axis < 2 and case.window:
                low = max(low, case.window[2 * axis])
                high = min(high, case.window[2 * axis + 1])
            if axis == 2 and case.height:
                low, high = max(low, 0.0), min(high, case.height)
        if high <= low:
            raise ValueError("No overlap between slices")
        return low, high

    i, j, _ = PLANE_AXES[plane]
    return *limits(i), *limits(j)


def match_cells(left: pv.PolyData, right: pv.PolyData) -> np.ndarray:
    """Pair the uniform cells bijectively without smoothing across a baffle."""
    centers = left.cell_centers().points
    distance, order = cKDTree(right.cell_centers().points).query(centers)
    if (
        left.n_cells != right.n_cells
        or len(np.unique(order)) != left.n_cells
        or distance.max() > 1e-6 * left.length
    ):
        raise ValueError("Expected matching cell centers on the uniform grid")
    return order


def differences(
    case: Case,
    plane: str,
    extent: Bounds,
    cuts: list[pv.PolyData],
    fields: tuple[pv.DataSet, pv.DataSet] | None,
) -> dict[str, np.ndarray]:
    """Compare cell pairs directly or interpolate both volumes on a 3D probe."""
    if fields is None:
        order = match_cells(*cuts)
        valid = np.ones(cuts[0].n_cells, dtype=bool)
        shape = valid.shape
        left, right = (m.cell_data for m in cuts)
    else:
        x, y, left, right, valid = probe_plane(
            fields, plane, extent, case.slice_origin
        )
        shape = x.shape
        if case.name == "cylinder":
            # The example STL has its axis at y = 0.6.
            if plane == "xz":
                y = case.slice_origin[1]
            elif plane == "yz":
                x, y = case.slice_origin[0], x
            valid &= np.ravel(np.hypot(x, y - 0.6) > 0.5)
        if not valid.any():
            raise ValueError(f"{case.name}: no common fluid samples")
        order = slice(None)

    out = {}
    for key in case.fields:
        a = np.asarray(left[key], dtype=float)
        b = np.asarray(right[key][order], dtype=float)
        if key == "U":
            u, v = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
            out["U"] = np.abs(u - v)
            out["vector"] = np.linalg.norm(a - b, axis=1)
            # atan2 stays accurate for nearly parallel vectors.
            angle = np.degrees(
                np.arctan2(
                    np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(axis=1)
                )
            )
            floor = 1e-8 * max(u[valid].max(), v[valid].max())
            out["angle"] = np.where(np.minimum(u, v) > floor, angle, np.nan)
        else:
            out[key] = np.abs(a - b)
    return {
        name: np.where(valid, values, np.nan).reshape(shape)
        for name, values in out.items()
    }
