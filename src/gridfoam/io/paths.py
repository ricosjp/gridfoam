"""Output paths and ParaView file-series helpers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from xml.sax.saxutils import quoteattr

from gridfoam.meta.config import OutputConfig


def format_index_label(index: int) -> str:
    """Zero-pad a step index as one integer.

    ParaView groups a file series only when the name contains a single
    integer immediately before the extension.

    Parameters
    ----------
    index : int
        Step or grid index.

    Returns
    -------
    str
        ``index`` zero-padded to six digits.

    Raises
    ------
    ValueError
        ``index`` is negative.
    """
    if index < 0:
        raise ValueError("a file-series index must be zero or positive")
    return f"{index:06d}"


def time_vtu_path(output: OutputConfig, index: int) -> Path:
    """``output_dir/base_name_<index>.vtu``.

    Parameters
    ----------
    output : OutputConfig
        Directory and base name of the series.
    index : int
        Step index placed before the extension.

    Returns
    -------
    Path
        ``output_dir/base_name_<index>.vtu``.
    """
    return (
        output.output_dir
        / f"{output.base_name}_{format_index_label(index)}.vtu"
    )


def time_vtp_path(output: OutputConfig, index: int) -> Path:
    """``output_dir/base_name_<index>.vtp``.

    Parameters
    ----------
    output : OutputConfig
        Directory and base name of the series.
    index : int
        Step index placed before the extension.

    Returns
    -------
    Path
        ``output_dir/base_name_<index>.vtp``.
    """
    return (
        output.output_dir
        / f"{output.base_name}_{format_index_label(index)}.vtp"
    )


def cells_pvd_path(output: OutputConfig) -> Path:
    """``output_dir/base_name_cells.pvd`` for the written ``.vtu`` files.

    Parameters
    ----------
    output : OutputConfig
        Directory and base name of the series.

    Returns
    -------
    Path
        ``output_dir/base_name_cells.pvd``.
    """
    return output.output_dir / f"{output.base_name}_cells.pvd"


def faces_pvd_path(output: OutputConfig) -> Path:
    """``output_dir/base_name_faces.pvd`` for the written ``.vtp`` files.

    Parameters
    ----------
    output : OutputConfig
        Directory and base name of the series.

    Returns
    -------
    Path
        ``output_dir/base_name_faces.pvd``.
    """
    return output.output_dir / f"{output.base_name}_faces.pvd"


def snapshot_dir(output: OutputConfig) -> Path:
    """Directory of ``.npz`` intermediates used to build VTK files.

    Parameters
    ----------
    output : OutputConfig
        Directory that contains the snapshot folder.

    Returns
    -------
    Path
        ``output_dir/snapshots``.
    """
    return output.output_dir / "snapshots"


def grid_snapshot_path(output: OutputConfig, grid_id: int) -> Path:
    """``snapshots/grid_<grid_id>.npz``.

    Parameters
    ----------
    output : OutputConfig
        Directory that contains the snapshot folder.
    grid_id : int
        Geometry identifier placed in the file name.

    Returns
    -------
    Path
        ``snapshots/grid_<grid_id>.npz``.
    """
    return snapshot_dir(output) / f"grid_{format_index_label(grid_id)}.npz"


def field_snapshot_path(output: OutputConfig, index: int) -> Path:
    """``snapshots/fields_<index>.npz``.

    Parameters
    ----------
    output : OutputConfig
        Directory that contains the snapshot folder.
    index : int
        Step index placed in the file name.

    Returns
    -------
    Path
        ``snapshots/fields_<index>.npz``.
    """
    return snapshot_dir(output) / f"fields_{format_index_label(index)}.npz"


def snapshot_series_path(output: OutputConfig) -> Path:
    """``snapshots/series.jsonl`` listing completed samples of this run.

    Parameters
    ----------
    output : OutputConfig
        Directory that contains the snapshot folder.

    Returns
    -------
    Path
        ``snapshots/series.jsonl``.
    """
    return snapshot_dir(output) / "series.jsonl"


def write_pvd(path: str | Path, entries: Sequence[tuple[float, str]]) -> Path:
    """Write a ParaView ``.pvd`` collection in one pass.

    Each ``entries`` item pairs simulation time with a file name relative to
    ``path``. An existing collection is replaced.

    Parameters
    ----------
    path : str or Path
        Destination ``.pvd`` path, replacing an existing file.
    entries : sequence of tuple of float and str
        Simulation time and a file name relative to ``path``.

    Returns
    -------
    Path
        The written collection.
    """
    destination = Path(path)
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1">',
        "  <Collection>",
        *(
            f'    <DataSet timestep="{time:.12g}" group="" part="0" '
            f"file={quoteattr(name)}/>"
            for time, name in entries
        ),
        "  </Collection>",
        "</VTKFile>",
        "",
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination
