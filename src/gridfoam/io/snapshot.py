"""Geometry and field archives, independent of VTK and the solver lifetime.

Field arrays retain their original shapes, dtypes and physical dimensions.
Archives are replaced atomically; a series record is appended only after a
complete field archive exists. No geometry is read while saving fields.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import numpy as np
from fluxel import CfdAxisProjectedMesh, ICfdMesh
from torch import Tensor

from gridfoam.core.grid._collapse import CollapseMap, collapse_mesh_arrays
from gridfoam.io.paths import (
    field_snapshot_path,
    grid_snapshot_path,
    snapshot_series_path,
)
from gridfoam.meta.config import OutputConfig
from gridfoam.utils.dimensions import PhlowerDimensionTensor, to_dimensions

if TYPE_CHECKING:
    from gridfoam.core.fields import CellField, FaceField
    from gridfoam.meta.field_names import FieldName

_FORMAT_VERSION = 1
FACE_SIDES = ("single", "domain", "immersed_owner", "immersed_neighbour")
# ndarray attributes of fluxel.ICfdMesh, stored under the same names.
_ICFD_MESH_ARRAYS = (
    "cell_centers",
    "cell_sizes",
    "cell_volumes",
    "cell_centroids",
    "cell_corners",
    "cell_levels",
    "internal_faces_owner",
    "internal_faces_neighbour",
    "internal_faces_axis",
    "internal_faces_area",
    "internal_faces_min",
    "internal_faces_max",
    "internal_faces_winding",
    "domain_bnd_faces_owner",
    "domain_bnd_faces_dir",
    "domain_bnd_faces_area",
    "domain_bnd_faces_min",
    "domain_bnd_faces_max",
)
# ndarray attributes of fluxel.ApIbmFaceData, stored as ``ap.<name>``.
_AP_ARRAYS = (
    "is_immersed_face",
    "dist_owner_to_bnd",
    "dist_neighbour_to_bnd",
    "owner_near_boundary",
    "neighbour_near_boundary",
    "owner_bnd_anchor_id",
    "neighbour_bnd_anchor_id",
    "owner_bnd_patch_id",
    "neighbour_bnd_patch_id",
    "owner_bnd_point",
    "neighbour_bnd_point",
    "owner_bnd_normal",
    "neighbour_bnd_normal",
    "owner_bnd_tangent",
    "neighbour_bnd_tangent",
)


def write_fluxel_mesh_snapshot(
    output: OutputConfig,
    fluxel_mesh: ICfdMesh,
    grid_id: int,
    *,
    collapse: CollapseMap | None = None,
) -> Path:
    """Save the ``ICfdMesh`` arrays as ``snapshots/grid_<grid_id>.npz``.

    Each public array is stored under its attribute name. An
    axis-projected grid also stores ``ap`` as ``ap.<attribute>``.
    ``grid_id`` is the file name, not an entry in the archive.  With
    ``collapse`` the arrays describe the merged mesh of a collapsed
    one-cell-thick grid instead, in the same layout, so the cell and face
    fields of that grid line up with the saved geometry.

    Parameters
    ----------
    output : OutputConfig
        Case output locations.
    fluxel_mesh : ICfdMesh
        Mesh to copy. After this returns, the file does not alias it.
    grid_id : int
        Zero-based id of this geometry. A remesh uses a new id.
    collapse : CollapseMap, optional
        ``grid.collapse_map`` of the grid built from ``fluxel_mesh``.

    Returns
    -------
    Path
        Written ``.npz`` file.
    """
    path = grid_snapshot_path(output, grid_id)
    arrays = {
        name: np.asarray(getattr(fluxel_mesh, name))
        for name in _ICFD_MESH_ARRAYS
    }
    if isinstance(fluxel_mesh, CfdAxisProjectedMesh):
        ap = fluxel_mesh.ap
        arrays.update(
            {f"ap.{name}": np.asarray(getattr(ap, name)) for name in _AP_ARRAYS}
        )
    if collapse is not None:
        arrays = collapse_mesh_arrays(arrays, collapse)
    _write_npz(path, arrays, overwrite=output.overwrite_file)
    return path


@dataclass(frozen=True)
class SnapshotRecord:
    """Small series entry; all field data stays in the separate NPZ file."""

    index: int
    time: float
    grid_id: int
    has_faces: bool

    def __post_init__(self) -> None:
        if self.index < 0 or self.grid_id < 0:
            raise ValueError("snapshot index and grid_id must be nonnegative")
        if not math.isfinite(self.time):
            raise ValueError("snapshot time must be finite")


@dataclass(frozen=True)
class FieldArray:
    """One saved cell array, with its original component axes and units."""

    values: np.ndarray
    dimension: PhlowerDimensionTensor


@dataclass(frozen=True)
class FaceArrays:
    """Single-sided faces and boundary sides, in ``FACE_SIDES`` order."""

    sides: tuple[np.ndarray, ...]
    dimension: PhlowerDimensionTensor


@dataclass(frozen=True)
class FieldSnapshot:
    """One output sample, detached from the grid and autograd graph."""

    record: SnapshotRecord
    cells: Mapping[str, FieldArray]
    faces: Mapping[str, FaceArrays]


def start_snapshot_series(output: OutputConfig) -> Path:
    """Start a fresh series so a shorter rerun excludes older samples.

    The JSONL header identifies the format and output base name. Following
    lines identify completed field snapshots. Existing NPZ files are kept;
    only records in this series are converted to VTK.

    Parameters
    ----------
    output : OutputConfig
        Directory and base name of the new series.

    Returns
    -------
    Path
        The new ``snapshots/series.jsonl``.
    """
    path = snapshot_series_path(output)
    header = {"format_version": _FORMAT_VERSION, "base_name": output.base_name}
    _write_bytes(
        path, (json.dumps(header) + "\n").encode(), output.overwrite_file
    )
    return path


def write_field_snapshot(
    output: OutputConfig,
    fields: Mapping[FieldName, CellField],
    index: int,
    time: float,
    *,
    grid_id: int,
    face_fields: Mapping[FieldName, FaceField] | None = None,
) -> Path:
    """Save cell/face data and metadata without reading the saved geometry.

    The single ``fields_<index>.npz`` contains JSON metadata (format, step,
    time, grid ID, field names and dimensions), cell arrays and four arrays
    per face field. Arrays keep their shape and dtype, including tensors.
    The caller must associate ``grid_id`` with this grid's saved geometry.
    Empty cell selections still produce a cell mesh during VTK conversion.

    A new series starts automatically if no manifest exists. Call
    ``start_snapshot_series`` explicitly before a new run in the same
    directory. These are visualization samples, not solver restart files.

    Parameters
    ----------
    output : OutputConfig
        Directory that receives the NPZ and the series manifest.
    fields : mapping of FieldName to CellField
        Cell fields saved in this sample.
    index : int
        Nonnegative step index.
    time : float
        Finite simulation time.
    grid_id : int
        Nonnegative id of the geometry saved for these fields.
    face_fields : mapping of FieldName to FaceField, or None, optional
        Face fields saved beside the cell fields.

    Returns
    -------
    Path
        The written ``fields_<index>.npz``.

    Raises
    ------
    ValueError
        The fields do not share one grid, or ``index``, ``time`` or
        ``grid_id`` is not a valid sample record.
    """
    faces = {} if face_fields is None else face_fields
    record = SnapshotRecord(index, time, grid_id, bool(faces))
    arrays: dict[str, np.ndarray] = {}
    cell_metadata = []
    face_metadata = []
    grid = None
    for number, (name, cell) in enumerate(fields.items()):
        if grid is not None and cell.grid is not grid:
            raise ValueError("all snapshot fields must belong to the same grid")
        grid = cell.grid
        arrays[f"cell.{number}"] = _array(cell.data)
        cell_metadata.append(
            {"name": name, "dimension": cell.dimension.to_dict()}
        )
    for number, (name, face) in enumerate(faces.items()):
        if grid is not None and face.grid is not grid:
            raise ValueError("all snapshot fields must belong to the same grid")
        grid = face.grid
        for side in FACE_SIDES:
            arrays[f"face.{number}.{side}"] = _array(getattr(face, side))
        face_metadata.append(
            {"name": name, "dimension": face.dimension.to_dict()}
        )
    metadata = {
        "format_version": _FORMAT_VERSION,
        **asdict(record),
        "cells": cell_metadata,
        "faces": face_metadata,
    }
    arrays["metadata"] = np.asarray(json.dumps(metadata))
    manifest = snapshot_series_path(output)
    if not manifest.exists():
        start_snapshot_series(output)
    _check_series_header(manifest, output)
    destination = field_snapshot_path(output, index)
    _write_npz(destination, arrays, overwrite=output.overwrite_file)
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(asdict(record)) + "\n")
    return destination


def read_field_snapshot(path: str | Path) -> FieldSnapshot:
    """Load one sample without a live mesh, Torch fields or a VTK object.

    Parameters
    ----------
    path : str or Path
        ``fields_<index>.npz`` to load.

    Returns
    -------
    FieldSnapshot
        Sample arrays and metadata, without a live mesh.

    Raises
    ------
    ValueError
        The format is unsupported, the record is invalid, or the face
        metadata is inconsistent.
    """
    with np.load(path, allow_pickle=False) as payload:
        metadata = json.loads(str(payload["metadata"].item()))
        _check_version(metadata)
        record = _record(metadata)
        cells = {
            item["name"]: FieldArray(
                payload[f"cell.{number}"],
                to_dimensions(item["dimension"]),
            )
            for number, item in enumerate(metadata["cells"])
        }
        faces = {
            item["name"]: FaceArrays(
                tuple(payload[f"face.{number}.{side}"] for side in FACE_SIDES),
                to_dimensions(item["dimension"]),
            )
            for number, item in enumerate(metadata["faces"])
        }
    if record.has_faces != bool(faces):
        raise ValueError(f"inconsistent face metadata in {path}")
    return FieldSnapshot(record, cells, faces)


def read_snapshot_series(output: OutputConfig) -> list[SnapshotRecord]:
    """Read completed samples in step order, using the latest duplicate.

    A final line interrupted before its terminating newline is ignored.
    A malformed complete record is an error. NPZ files absent from this
    manifest are not part of the current run.

    Parameters
    ----------
    output : OutputConfig
        Directory whose ``snapshots/series.jsonl`` is read.

    Returns
    -------
    list of SnapshotRecord
        Completed samples in step order, keeping the latest record for
        a repeated index.

    Raises
    ------
    ValueError
        The series header does not match ``output``, or a complete
        record is malformed.
    """
    path = snapshot_series_path(output)
    _check_series_header(path, output)
    records: dict[int, SnapshotRecord] = {}
    with path.open(encoding="utf-8") as stream:
        next(stream)
        for line in stream:
            if not line.endswith("\n"):
                break
            record = _record(json.loads(line))
            records[record.index] = record
    return [records[index] for index in sorted(records)]


def _check_series_header(path: Path, output: OutputConfig) -> None:
    with path.open(encoding="utf-8") as stream:
        header = json.loads(stream.readline())
    _check_version(header)
    if header["base_name"] != output.base_name:
        raise ValueError(f"snapshot series belongs to {header['base_name']!r}")


def _check_version(metadata: dict) -> None:
    if metadata.get("format_version") != _FORMAT_VERSION:
        raise ValueError("unsupported snapshot format_version")


def _record(metadata: dict) -> SnapshotRecord:
    return SnapshotRecord(
        metadata["index"],
        metadata["time"],
        metadata["grid_id"],
        metadata["has_faces"],
    )


def _array(values: Tensor) -> np.ndarray:
    return np.ascontiguousarray(values.detach().cpu().numpy())


def _write_npz(
    path: Path, arrays: Mapping[str, np.ndarray], *, overwrite: bool
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, suffix=".tmp", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            np.savez(stream, allow_pickle=False, **arrays)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_bytes(path: Path, data: bytes, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, suffix=".tmp", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
