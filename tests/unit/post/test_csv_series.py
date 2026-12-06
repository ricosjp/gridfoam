"""Incremental CSV series."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from gridfoam.post.csv_series import CsvSeries


def _read(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.reader(stream))


class TestErrorHandling:
    """Existing files and unwritable targets raise instead of writing."""

    def test_existing_file_without_overwrite_raises_and_is_kept(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "series.csv"
        path.write_text("keep")
        with pytest.raises(FileExistsError):
            CsvSeries(path, ["a"], overwrite=False)
        assert path.read_text() == "keep"

    def test_append_to_directory_target_raises(self, tmp_path: Path) -> None:
        series = CsvSeries(tmp_path / "series.csv", ["a"])
        series.path.unlink()
        series.path.mkdir()
        with pytest.raises(IsADirectoryError):
            series.append([1])


class TestNumerics:
    """Header and rows are on disk as soon as they are written."""

    def test_header_is_written_on_creation(self, tmp_path: Path) -> None:
        series = CsvSeries(tmp_path / "series.csv", ["time", "value"])
        assert _read(series.path) == [["time", "value"]]

    def test_rows_are_appended_in_order(self, tmp_path: Path) -> None:
        series = CsvSeries(tmp_path / "series.csv", ["time", "value"])
        series.append([0.5, 1])
        series.append([1.0, "x"])
        assert _read(series.path) == [
            ["time", "value"],
            ["0.5", "1"],
            ["1.0", "x"],
        ]

    def test_missing_directories_are_created(self, tmp_path: Path) -> None:
        path = tmp_path / "a" / "b" / "series.csv"
        CsvSeries(path, ["a"])
        assert path.is_file()

    def test_overwrite_discards_previous_rows(self, tmp_path: Path) -> None:
        path = tmp_path / "series.csv"
        CsvSeries(path, ["a"]).append([1])
        CsvSeries(path, ["a"], overwrite=True)
        assert _read(path) == [["a"]]

    def test_new_file_is_allowed_without_overwrite(
        self, tmp_path: Path
    ) -> None:
        series = CsvSeries(tmp_path / "series.csv", ["a"], overwrite=False)
        series.append([2])
        assert _read(series.path) == [["a"], ["2"]]

    def test_fields_with_delimiters_are_quoted(self, tmp_path: Path) -> None:
        series = CsvSeries(tmp_path / "series.csv", ["name"])
        series.append(["a,b"])
        assert _read(series.path)[1] == ["a,b"]
