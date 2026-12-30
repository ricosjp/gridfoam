"""Read native mesh slices and probe two fluid volumes at the same points."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pyvista as pv

Bounds = tuple[float, float, float, float]
Origin = tuple[float, float, float]
# Horizontal, vertical and normal axes in physical coordinates.
PLANE_AXES = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}


def gridfoam_samples(output_dir: Path, case_name: str) -> dict[float, Path]:
    """Read physical times from the current PVD, ignoring leftover VTUs."""
    collection = output_dir / f"{case_name}_cells.pvd"
    return {
        float(entry.attrib["timestep"]): output_dir / entry.attrib["file"]
        for entry in ET.parse(collection).findall(".//DataSet")
    }


def gridfoam_fluid(volume: pv.DataSet, keep: np.ndarray) -> pv.UnstructuredGrid:
    """Merge shared vertices only after excluding immersed cells."""
    fluid = volume.extract_cells(keep)
    fluid.point_data.clear()
    # Each gridfoam hex owns eight vertices, even where its neighbors meet.
    return fluid.clean(tolerance=1e-9)


def point_fields(
    volume: pv.DataSet, names: tuple[str, ...] = ("U", "p")
) -> pv.DataSet:
    """Prefer reader vertex values and preserve native cells."""
    if not set(names).issubset(volume.point_data):
        fields = volume.cell_data_to_point_data()
        if not isinstance(fields, pv.DataSet):
            raise TypeError("Expected a volume with vertex fields")
        return fields
    fields = volume.copy(deep=False)
    fields.cell_data.clear()
    return fields


def cut(
    volume: pv.DataSet, plane: str, origin: Origin = (0.0, 0.0, 0.0)
) -> pv.PolyData:
    normal = PLANE_AXES[plane][2]
    mesh = volume.slice(normal=np.eye(3)[normal], origin=origin)
    if not isinstance(mesh, pv.PolyData) or not mesh.n_cells:
        raise ValueError(f"Empty {plane} slice")
    mesh.point_data.clear()
    if "U" in mesh.cell_data:
        mesh.cell_data["speed"] = np.linalg.norm(mesh.cell_data["U"], axis=1)
    return mesh


def probe_plane(
    fields: tuple[pv.DataSet, pv.DataSet],
    plane: str,
    bounds: Bounds,
    origin: Origin = (0.0, 0.0, 0.0),
) -> tuple[
    np.ndarray,
    np.ndarray,
    pv.DataSetAttributes,
    pv.DataSetAttributes,
    np.ndarray,
]:
    """Sample 3D vertex fields at pixel centers in the shared fluid domain."""
    x0, x1, y0, y1 = bounds
    nx = 720
    ny = max(1, round(nx * (y1 - y0) / (x1 - x0)))
    x, y = np.meshgrid(
        x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx,
        y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny,
    )
    i, j, normal = PLANE_AXES[plane]
    points = np.empty((x.size, 3))
    points[:, normal] = origin[normal]
    points[:, i], points[:, j] = x.ravel(), y.ravel()
    probe = pv.PolyData(points)
    left, right = (
        probe.sample(volume, locator="cell_tree").point_data
        for volume in fields
    )
    valid = left["vtkValidPointMask"].astype(bool) & right[
        "vtkValidPointMask"
    ].astype(bool)
    return x, y, left, right, valid
