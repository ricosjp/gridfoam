"""Convert saved samples to VTK, reusing one grid's geometry at a time."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np
import pyvista as pv
from jaxtyping import Float

from gridfoam.io.paths import (
    cells_pvd_path,
    faces_pvd_path,
    field_snapshot_path,
    grid_snapshot_path,
    time_vtp_path,
    time_vtu_path,
    write_pvd,
)
from gridfoam.io.snapshot import (
    FACE_SIDES,
    FieldSnapshot,
    SnapshotRecord,
    read_field_snapshot,
    read_snapshot_series,
)
from gridfoam.meta.config import OutputConfig

logger = logging.getLogger(__name__)
_HEX_POINTS = 8
_DIMENSION_BASES = ("M", "L", "T", "Theta", "N", "I", "J")
_FACE_GEOMETRY_ARRAYS = (
    "internal_faces_owner",
    "internal_faces_neighbour",
    "internal_faces_axis",
    "internal_faces_area",
    "domain_bnd_faces_owner",
    "domain_bnd_faces_dir",
    "ap.is_immersed_face",
)


@dataclass
class _Geometry:
    cells: pv.UnstructuredGrid
    faces: pv.PolyData | None
    face_counts: tuple[int, ...]


def export_snapshots(
    output: OutputConfig,
    *,
    overwrite: bool | None = None,
    shrink: float = 1.0,
    offset: float = 0.0,
) -> tuple[Path, Path | None]:
    """Write VTU/VTP files and PVD collections from the current series.

    Geometry is read and built once per ``grid_id``. Samples are grouped
    by that ID, then loaded one at a time; memory does not grow with the
    number of saved fields. PVD entries remain ordered by step index.
    Face sides follow ``single, domain, immersed_owner, immersed_neighbour``;
    tensor component axes are flattened in C order for VTK.

    ``output`` locates the archives and names the datasets. Saved samples
    determine which fields and face datasets exist, independent of current
    export flags. ``overwrite=None`` uses ``output.overwrite_file``.
    ``shrink`` and ``offset`` adjust face quads for visualization only.

    This can run after completion, after an interrupted simulation, or
    while inspecting completed samples of a paused run. No solver or grid
    construction is needed. Returns the cell and optional face PVD paths.

    Parameters
    ----------
    output : OutputConfig
        Directory of the archives and the dataset names.
    overwrite : bool or None, optional
        Replace existing VTK files, or follow ``output.overwrite_file``
        when ``None``.
    shrink : float, optional
        Positive scale applied to face quads.
    offset : float, optional
        Finite shift applied to face quads.

    Returns
    -------
    cell_pvd : Path
        Cell collection for the written ``.vtu`` files.
    face_pvd : Path or None
        Face collection when face datasets are written.

    Raises
    ------
    ValueError
        ``shrink`` is not a positive finite scale, ``offset`` is not
        finite, or a field snapshot disagrees with the series.
    """
    if not math.isfinite(shrink) or shrink <= 0:
        raise ValueError("shrink must be a positive finite scale")
    if not math.isfinite(offset):
        raise ValueError("offset must be finite")
    records = read_snapshot_series(output)
    allow_overwrite = output.overwrite_file if overwrite is None else overwrite
    cell_pvd = cells_pvd_path(output)
    has_faces = any(record.has_faces for record in records)
    face_pvd = faces_pvd_path(output)
    # A shorter rerun with face output disabled must clear an older series.
    write_faces = has_faces or face_pvd.exists()
    _check_sources_and_destinations(
        output, records, write_faces=write_faces, overwrite=allow_overwrite
    )
    _write_samples(output, records, shrink=shrink, offset=offset)
    write_pvd(
        cell_pvd,
        [
            (record.time, time_vtu_path(output, record.index).name)
            for record in records
        ],
    )
    if write_faces:
        write_pvd(
            face_pvd,
            [
                (record.time, time_vtp_path(output, record.index).name)
                for record in records
                if record.has_faces
            ],
        )
    return cell_pvd, face_pvd if write_faces else None


def _check_sources_and_destinations(
    output: OutputConfig,
    records: Sequence[SnapshotRecord],
    *,
    write_faces: bool,
    overwrite: bool,
) -> None:
    """Require every saved sample, and free destinations unless overwriting.

    Raises
    ------
    FileNotFoundError
        A field or grid snapshot of the series is missing.
    FileExistsError
        A destination exists and ``overwrite`` is false.
    """
    destinations = [cells_pvd_path(output)]
    if write_faces:
        destinations.append(faces_pvd_path(output))
    for record in records:
        destinations.append(time_vtu_path(output, record.index))
        if record.has_faces:
            destinations.append(time_vtp_path(output, record.index))
        if not field_snapshot_path(output, record.index).is_file():
            raise FileNotFoundError(field_snapshot_path(output, record.index))
        if not grid_snapshot_path(output, record.grid_id).is_file():
            raise FileNotFoundError(grid_snapshot_path(output, record.grid_id))
    if not overwrite:
        for destination in destinations:
            if destination.exists():
                raise FileExistsError(destination)


def _write_samples(
    output: OutputConfig,
    records: Sequence[SnapshotRecord],
    *,
    shrink: float,
    offset: float,
) -> None:
    """Write one VTU (and VTP) per sample, building each grid once.

    Raises
    ------
    ValueError
        A field snapshot disagrees with the series.
    """
    logger.info("Converting %d saved samples to VTK", len(records))
    ordered = sorted(records, key=lambda record: (record.grid_id, record.index))
    for grid_id, group in groupby(ordered, key=lambda record: record.grid_id):
        samples = list(group)
        geometry = _load_geometry(
            grid_snapshot_path(output, grid_id),
            with_faces=any(record.has_faces for record in samples),
            shrink=shrink,
            offset=offset,
        )
        for record in samples:
            snapshot = read_field_snapshot(
                field_snapshot_path(output, record.index)
            )
            if snapshot.record != record:
                raise ValueError(
                    "field snapshot disagrees with series at step "
                    f"{record.index}"
                )
            _write_sample(output, snapshot, geometry)
            del snapshot
        # Release this grid before constructing the next geometry.
        del geometry


def _load_geometry(
    path: Path,
    *,
    with_faces: bool,
    shrink: float,
    offset: float,
) -> _Geometry:
    """Read each required mesh array once for both cell and face datasets."""
    with np.load(path, allow_pickle=False) as payload:
        corners = np.asarray(payload["cell_corners"], dtype=np.float64)
        arrays = (
            {
                name: payload[name]
                for name in _FACE_GEOMETRY_ARRAYS
                if name in payload.files
            }
            if with_faces
            else {}
        )
    cells = _hexahedron_grid(corners)
    if not with_faces:
        return _Geometry(cells, None, ())
    sides = _face_quads(corners, arrays, shrink=shrink, offset=offset)
    faces = _quad_polydata(np.concatenate(sides, axis=0))
    return _Geometry(cells, faces, tuple(side.shape[0] for side in sides))


def _write_sample(
    output: OutputConfig, sample: FieldSnapshot, geometry: _Geometry
) -> None:
    cells = geometry.cells
    cells.cell_data.clear()
    cells.field_data.clear()
    for name, field in sample.cells.items():
        _validate_rows(name, field.values, cells.n_cells)
        cells.cell_data[name] = _vtk_components(field.values)
        cells.field_data[f"dimensions:{name}"] = np.asarray(
            [field.dimension.to_dict()[base] for base in _DIMENSION_BASES]
        )
    _set_sample_metadata(cells, sample)
    destination = time_vtu_path(output, sample.record.index)
    destination.parent.mkdir(parents=True, exist_ok=True)
    cells.save(destination)
    cells.cell_data.clear()
    if not sample.faces:
        return
    faces = geometry.faces
    assert faces is not None
    faces.cell_data.clear()
    faces.field_data.clear()
    for name, face in sample.faces.items():
        for side_name, values, count in zip(
            FACE_SIDES, face.sides, geometry.face_counts, strict=True
        ):
            _validate_rows(f"{name}.{side_name}", values, count)
        shapes = {values.shape[1:] for values in face.sides}
        if len(shapes) != 1:
            raise ValueError(
                f"{name}: face sides have different component shapes"
            )
        faces.cell_data[name] = np.concatenate(
            [_vtk_components(values) for values in face.sides], axis=0
        )
        faces.field_data[f"dimensions:{name}"] = np.asarray(
            [face.dimension.to_dict()[base] for base in _DIMENSION_BASES]
        )
    _set_sample_metadata(faces, sample)
    faces.save(time_vtp_path(output, sample.record.index))
    faces.cell_data.clear()


def _set_sample_metadata(grid: pv.DataSet, sample: FieldSnapshot) -> None:
    grid.field_data["TimeValue"] = np.asarray(
        [sample.record.time], dtype=np.float64
    )
    grid.field_data["GridId"] = np.asarray(
        [sample.record.grid_id], dtype=np.int64
    )
    grid.field_data["StepIndex"] = np.asarray(
        [sample.record.index], dtype=np.int64
    )


def _validate_rows(name: str, values: np.ndarray, expected: int) -> None:
    if values.ndim < 1 or values.shape[0] != expected:
        raise ValueError(
            f"{name}: expected {expected} rows from the grid snapshot, "
            f"got {values.shape}"
        )


def _vtk_components(array: np.ndarray) -> np.ndarray:
    if array.ndim == 1:
        return np.ascontiguousarray(array)
    return np.ascontiguousarray(
        array.reshape(array.shape[0], math.prod(array.shape[1:]))
    )


def _face_quads(
    corners: np.ndarray,
    arrays: Mapping[str, np.ndarray],
    *,
    shrink: float,
    offset: float,
) -> tuple[np.ndarray, ...]:
    """Quads in pack order, including both sides of each immersed face."""
    owner = arrays["internal_faces_owner"].astype(np.int64)
    neighbour = arrays["internal_faces_neighbour"].astype(np.int64)
    axis = arrays["internal_faces_axis"].astype(np.int64)
    area = arrays["internal_faces_area"]
    domain_owner = arrays["domain_bnd_faces_owner"].astype(np.int64)
    domain_dir = arrays["domain_bnd_faces_dir"].astype(np.int64)
    immersed = arrays.get(
        "ap.is_immersed_face", np.zeros(owner.shape, dtype=bool)
    ).astype(bool)
    if immersed.shape != owner.shape:
        raise ValueError("ap.is_immersed_face must match internal_faces_owner")
    positive = area[np.arange(axis.shape[0]), axis] >= 0
    direction = axis * 2 + positive.astype(np.int64)
    single, cut = np.flatnonzero(~immersed), np.flatnonzero(immersed)
    return (
        _owner_quads(corners, owner[single], direction[single], shrink, offset),
        _owner_quads(corners, domain_owner, domain_dir, shrink, offset),
        _owner_quads(corners, owner[cut], direction[cut], shrink, offset),
        _owner_quads(
            corners, neighbour[cut], direction[cut] ^ 1, shrink, offset
        ),
    )


def _owner_quads(
    cell_corners: Float[np.ndarray, " C 8 3"],
    owner: np.ndarray,
    direction: np.ndarray,
    shrink: float,
    offset: float,
) -> Float[np.ndarray, " F 4 3"]:
    """Four hex corners for each owner face. ``direction`` is 0..5.

    The corner rows follow VTK's hexahedron faces, which are fluxel's
    ``XMinus, XPlus, YMinus, YPlus, ZMinus, ZPlus``. ``shrink`` and
    ``offset`` are applied about that owner cell.
    """
    local = np.array(
        [
            [0, 4, 7, 3],
            [1, 2, 6, 5],
            [0, 1, 5, 4],
            [3, 7, 6, 2],
            [0, 3, 2, 1],
            [4, 5, 6, 7],
        ],
        dtype=np.int64,
    )
    quads = cell_corners[owner[:, None], local[direction]]
    if shrink == 1.0 and offset == 0.0:
        return quads
    centers = cell_corners[owner].mean(axis=1)
    placed = centers[:, None, :] + shrink * (quads - centers[:, None, :])
    if offset == 0.0:
        return placed
    outward = quads.mean(axis=1) - centers
    length = np.linalg.vector_norm(outward, axis=1)
    unit = np.zeros_like(outward)
    nonzero = length > 0.0
    unit[nonzero] = outward[nonzero] / length[nonzero, None]
    return placed + (offset * unit)[:, None, :]


def _quad_polydata(
    face_corners: Float[np.ndarray, " F 4 3"],
) -> pv.PolyData:
    """One polygon per face, using points ``4 * i`` through ``4 * i + 3``."""
    n_faces = face_corners.shape[0]
    points = np.ascontiguousarray(face_corners.reshape(n_faces * 4, 3))
    connectivity = np.empty((n_faces, 5), dtype=np.int64)
    connectivity[:, 0] = 4
    connectivity[:, 1:] = np.arange(n_faces * 4, dtype=np.int64).reshape(
        n_faces, 4
    )
    return pv.PolyData(points, connectivity.reshape(-1))


def _hexahedron_grid(
    cell_corners: Float[np.ndarray, " C 8 3"],
) -> pv.UnstructuredGrid:
    """Hexahedra whose points are ``cell_corners`` in stored order.

    Cell ``i`` uses points ``8 * i`` through ``8 * i + 7``. Shared faces
    are not welded, so a hanging-node corner stays on its own cell.
    """
    n_cells = cell_corners.shape[0]
    points = np.ascontiguousarray(
        cell_corners.reshape(n_cells * _HEX_POINTS, 3)
    )
    connectivity = np.empty((n_cells, _HEX_POINTS + 1), dtype=np.int64)
    connectivity[:, 0] = _HEX_POINTS
    connectivity[:, 1:] = np.arange(
        n_cells * _HEX_POINTS, dtype=np.int64
    ).reshape(n_cells, _HEX_POINTS)
    celltypes = np.full(n_cells, int(pv.CellType.HEXAHEDRON), dtype=np.uint8)
    return pv.UnstructuredGrid(connectivity.reshape(-1), celltypes, points)
