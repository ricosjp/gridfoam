"""File-series names and ParaView collection files."""

from __future__ import annotations

from pathlib import Path

import pytest

from gridfoam.io.paths import (
    cells_pvd_path,
    faces_pvd_path,
    field_snapshot_path,
    format_index_label,
    grid_snapshot_path,
    snapshot_dir,
    snapshot_series_path,
    time_vtp_path,
    time_vtu_path,
    write_pvd,
)
from gridfoam.meta.config import OutputConfig


def _output(directory: Path) -> OutputConfig:
    return OutputConfig(output_dir=directory, base_name="run")


class TestErrorHandling:
    """A file-series index has to be zero or positive."""

    @pytest.mark.parametrize("index", [-1, -5])
    def test_rejects_negative_index(self, index: int) -> None:
        with pytest.raises(ValueError, match="zero or positive"):
            format_index_label(index)


class TestNumerics:
    """Zero-padded names and the written collection."""

    @pytest.mark.parametrize(
        ("index", "label"),
        [(0, "000000"), (42, "000042"), (1_234_567, "1234567")],
    )
    def test_index_label_is_zero_padded_to_six_digits(
        self, index: int, label: str
    ) -> None:
        assert format_index_label(index) == label

    def test_series_paths_join_output_dir_and_base_name(
        self, tmp_path: Path
    ) -> None:
        output = _output(tmp_path)
        assert time_vtu_path(output, 3) == tmp_path / "run_000003.vtu"
        assert time_vtp_path(output, 3) == tmp_path / "run_000003.vtp"
        assert cells_pvd_path(output) == tmp_path / "run_cells.pvd"
        assert faces_pvd_path(output) == tmp_path / "run_faces.pvd"
        assert snapshot_dir(output) == tmp_path / "snapshots"
        assert grid_snapshot_path(output, 1) == (
            tmp_path / "snapshots" / "grid_000001.npz"
        )
        assert field_snapshot_path(output, 1) == (
            tmp_path / "snapshots" / "fields_000001.npz"
        )
        assert snapshot_series_path(output) == (
            tmp_path / "snapshots" / "series.jsonl"
        )

    def test_write_pvd_lists_steps_and_escapes_file_names(
        self, tmp_path: Path
    ) -> None:
        destination = write_pvd(
            tmp_path / "out" / "cells.pvd",
            [(0.1, "a&b.vtu"), (2.0, "c.vtu")],
        )
        text = destination.read_text(encoding="utf-8")
        assert text == (
            '<?xml version="1.0"?>\n'
            '<VTKFile type="Collection" version="0.1">\n'
            "  <Collection>\n"
            '    <DataSet timestep="0.1" group="" part="0" '
            'file="a&amp;b.vtu"/>\n'
            '    <DataSet timestep="2" group="" part="0" file="c.vtu"/>\n'
            "  </Collection>\n"
            "</VTKFile>\n"
        )
        assert destination == tmp_path / "out" / "cells.pvd"
