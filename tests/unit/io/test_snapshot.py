"""Snapshot records, field and mesh archives, and the series manifest."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO

import fluxel
import numpy as np
import pytest
import pyvista as pv
import torch
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.io.paths import snapshot_series_path
from gridfoam.io.snapshot import (
    SnapshotRecord,
    read_field_snapshot,
    read_snapshot_series,
    start_snapshot_series,
    write_field_snapshot,
    write_fluxel_mesh_snapshot,
)
from gridfoam.meta.config import OutputConfig
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless, dimVelocity

_Point = tuple[float, float, float]
_Regions = Sequence[tuple[_Point, _Point, int]]


def _output(directory: Path, *, overwrite: bool = True) -> OutputConfig:
    return OutputConfig(
        output_dir=directory,
        base_name="run",
        overwrite_file=overwrite,
    )


def _velocity(grid: AxisProjectedGrid, values: Tensor) -> CellField:
    return CellField(grid, values, dimVelocity, name=field_name("U"))


def _fluxel_mesh(
    resolution: tuple[int, int, int] = (2, 2, 1),
    *,
    target_level: int = 0,
    refinement_regions: _Regions = (),
    mesh_path: Path | None = None,
) -> fluxel.CfdAxisProjectedMesh:
    return fluxel.FluxelManager(
        fluxel.BoundingBox((0.0, 0.0, 0.0), (1.0, 1.0, 0.1)),
        resolution,
        0,
    ).build_axis_projected_mesh(
        None if mesh_path is None else str(mesh_path),
        target_level,
        list(refinement_regions),
    )


def _plate(tmp_path: Path) -> Path:
    """STL plate normal to ``x`` through the full thickness."""
    path = tmp_path / "plate.stl"
    pv.Plane(
        center=(0.53, 0.5, 0.05),
        direction=(1, 0, 0),
        i_size=0.3,
        j_size=0.4,
    ).triangulate().save(path)
    return path


def _collapsed_mesh_arrays(
    tmp_path: Path, *, mesh_path: Path | None = None
) -> tuple[AxisProjectedGrid, dict[str, np.ndarray]]:
    """Save a refined one-cell-thick mesh collapsed along ``z``.

    The ``8 x 8 x 1`` root mesh has its central quarter refined once, so
    Fluxel also splits those cells along ``z`` and the collapse merges them.
    """
    mesh = _fluxel_mesh(
        (8, 8, 1),
        target_level=1,
        refinement_regions=[((0.25, 0.25, 0.0), (0.75, 0.75, 0.1), 1)],
        mesh_path=mesh_path,
    )
    grid = AxisProjectedGrid.create(
        mesh, dtype=torch.float64, device=torch.device("cpu")
    ).collapse_empty_axes(
        (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS)
    )
    path = write_fluxel_mesh_snapshot(
        _output(tmp_path), mesh, 0, collapse=grid.collapse_map
    )
    with np.load(path) as payload:
        return grid, {name: np.array(payload[name]) for name in payload}


def _rewrite_metadata(path: Path, **updates: object) -> None:
    with np.load(path) as payload:
        metadata = json.loads(str(payload["metadata"].item()))
        arrays = {key: np.array(payload[key]) for key in payload.files}
    metadata.update(updates)
    arrays["metadata"] = np.asarray(json.dumps(metadata))
    np.savez(path, **arrays)  # pyrefly: ignore [bad-argument-type]


class TestErrorHandling:
    """Invalid records, mixed grids and archives that must not be replaced."""

    @pytest.mark.parametrize(
        ("index", "time", "grid_id", "match"),
        [
            (-1, 0.0, 0, "nonnegative"),
            (0, 0.0, -1, "nonnegative"),
            (0, float("nan"), 0, "finite"),
            (0, float("inf"), 0, "finite"),
        ],
    )
    def test_record_rejects_negative_ids_and_non_finite_time(
        self, index: int, time: float, grid_id: int, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            SnapshotRecord(index, time, grid_id, False)

    def test_rejects_fields_on_different_grids(self, tmp_path: Path) -> None:
        first = make_grid((2, 2, 1))
        second = make_grid((2, 2, 1))
        fields = {
            field_name("a"): CellField.uniform(first, 1.0, dimless),
            field_name("b"): CellField.uniform(second, 1.0, dimless),
        }
        with pytest.raises(ValueError, match="same grid"):
            write_field_snapshot(_output(tmp_path), fields, 0, 0.0, grid_id=0)

    def test_refuses_to_replace_a_field_archive(self, tmp_path: Path) -> None:
        output = _output(tmp_path, overwrite=False)
        grid = make_grid((2, 2, 1))
        cell = CellField.uniform(grid, 1.0, dimless)
        write_field_snapshot(
            output, {field_name("psi"): cell}, 0, 0.0, grid_id=0
        )
        with pytest.raises(FileExistsError):
            write_field_snapshot(
                output, {field_name("psi"): cell}, 0, 1.0, grid_id=0
            )

    def test_failed_write_preserves_mesh_and_removes_partial_archive(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mesh = _fluxel_mesh()
        output = _output(tmp_path)
        path = write_fluxel_mesh_snapshot(output, mesh, 0)
        original = path.read_bytes()
        files = set(path.parent.iterdir())

        def interrupted(stream: BinaryIO, **arrays: object) -> None:
            stream.write(b"incomplete")
            raise OSError("write interrupted")

        monkeypatch.setattr(np, "savez", interrupted)
        with pytest.raises(OSError, match="write interrupted"):
            write_fluxel_mesh_snapshot(output, mesh, 0)
        assert path.read_bytes() == original
        assert set(path.parent.iterdir()) == files

    def test_refuses_to_replace_a_mesh_archive(self, tmp_path: Path) -> None:
        mesh = _fluxel_mesh()
        output = _output(tmp_path, overwrite=False)
        write_fluxel_mesh_snapshot(output, mesh, 0)
        with pytest.raises(FileExistsError):
            write_fluxel_mesh_snapshot(output, mesh, 0)

    def test_refuses_to_replace_the_series(self, tmp_path: Path) -> None:
        output = _output(tmp_path, overwrite=False)
        start_snapshot_series(output)
        with pytest.raises(FileExistsError):
            start_snapshot_series(output)

    def test_rejects_series_of_another_base_name(self, tmp_path: Path) -> None:
        start_snapshot_series(_output(tmp_path))
        other = OutputConfig(output_dir=tmp_path, base_name="other")
        with pytest.raises(ValueError, match="belongs to 'run'"):
            read_snapshot_series(other)

    def test_rejects_invalid_record_in_series(self, tmp_path: Path) -> None:
        output = _output(tmp_path)
        path = start_snapshot_series(output)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {
                        "index": -1,
                        "time": 0.0,
                        "grid_id": 0,
                        "has_faces": False,
                    }
                )
                + "\n"
            )
        with pytest.raises(ValueError, match="nonnegative"):
            read_snapshot_series(output)

    def test_rejects_unsupported_format_version(self, tmp_path: Path) -> None:
        grid = make_grid((2, 2, 1))
        cell = CellField.uniform(grid, 1.0, dimless)
        path = write_field_snapshot(
            _output(tmp_path),
            {field_name("psi"): cell},
            0,
            0.0,
            grid_id=0,
        )
        _rewrite_metadata(path, format_version=0)
        with pytest.raises(ValueError, match="unsupported snapshot"):
            read_field_snapshot(path)

    def test_rejects_face_flag_without_face_metadata(
        self, tmp_path: Path
    ) -> None:
        """``has_faces`` has to agree with the face metadata list."""
        grid = make_grid((2, 2, 1))
        cell = CellField.uniform(grid, 1.0, dimless)
        face = FaceField.filled(grid, dimless, 1.0)
        path = write_field_snapshot(
            _output(tmp_path),
            {field_name("psi"): cell},
            0,
            0.0,
            grid_id=0,
            face_fields={field_name("phi"): face},
        )
        _rewrite_metadata(path, has_faces=False)
        with pytest.raises(ValueError, match="inconsistent face metadata"):
            read_field_snapshot(path)


class TestNumerics:
    """Round-tripped arrays, dimensions and the latest series record."""

    def test_cell_and_face_fields_round_trip(self, tmp_path: Path) -> None:
        grid = make_grid((2, 2, 1))
        values = torch.arange(grid.num_cells * 3, dtype=grid.dtype).reshape(
            grid.num_cells, 3
        )
        cell = _velocity(grid, values)
        face = FaceField.filled(grid, dimless, 1.25, name=field_name("phi"))
        path = write_field_snapshot(
            _output(tmp_path),
            {field_name("U"): cell},
            2,
            0.25,
            grid_id=1,
            face_fields={field_name("phi"): face},
        )
        loaded = read_field_snapshot(path)
        assert loaded.record == SnapshotRecord(2, 0.25, 1, True)
        saved = loaded.cells["U"]
        np.testing.assert_array_equal(saved.values, values.numpy())
        assert saved.values.dtype == np.float64
        assert saved.values.shape == (grid.num_cells, 3)
        assert saved.dimension == dimVelocity
        sides = loaded.faces["phi"]
        assert sides.dimension == dimless
        expected_sides = (
            face.single,
            face.domain,
            face.immersed_owner,
            face.immersed_neighbour,
        )
        assert len(sides.sides) == len(expected_sides)
        for actual, expected in zip(sides.sides, expected_sides, strict=True):
            np.testing.assert_array_equal(
                actual, expected.detach().cpu().numpy()
            )

    def test_empty_snapshot_starts_the_series(self, tmp_path: Path) -> None:
        output = _output(tmp_path)
        path = write_field_snapshot(output, {}, 0, 0.0, grid_id=0)
        loaded = read_field_snapshot(path)
        assert loaded.cells == {}
        assert loaded.faces == {}
        assert loaded.record.has_faces is False
        assert snapshot_series_path(output).is_file()
        assert read_snapshot_series(output) == [
            SnapshotRecord(0, 0.0, 0, False)
        ]

    def test_series_keeps_the_latest_index_and_ignores_a_partial_line(
        self, tmp_path: Path
    ) -> None:
        output = _output(tmp_path)
        grid = make_grid((2, 2, 1))
        cell = CellField.uniform(grid, 1.0, dimless)
        fields = {field_name("psi"): cell}
        write_field_snapshot(output, fields, 1, 0.0, grid_id=0)
        write_field_snapshot(output, fields, 0, 0.5, grid_id=2)
        write_field_snapshot(output, fields, 1, 1.25, grid_id=0)
        with snapshot_series_path(output).open("a", encoding="utf-8") as stream:
            stream.write('{"index": 9')
        records = read_snapshot_series(output)
        assert [record.index for record in records] == [0, 1]
        assert records[0].time == pytest.approx(0.5)
        assert records[0].grid_id == 2
        assert records[1].time == pytest.approx(1.25)

    def test_mesh_archive_stores_fluxel_arrays(self, tmp_path: Path) -> None:
        mesh = _fluxel_mesh()
        path = write_fluxel_mesh_snapshot(_output(tmp_path), mesh, 3)
        assert path == tmp_path / "snapshots" / "grid_000003.npz"
        with np.load(path) as saved:
            np.testing.assert_array_equal(
                saved["cell_centers"], np.asarray(mesh.cell_centers)
            )
            np.testing.assert_array_equal(
                saved["cell_volumes"], np.asarray(mesh.cell_volumes)
            )
            np.testing.assert_array_equal(
                saved["ap.owner_bnd_normal"],
                np.asarray(mesh.ap.owner_bnd_normal),
            )
            assert "ap.is_immersed_face" in saved.files

    def test_collapsed_mesh_cells_match_collapsed_grid(
        self, tmp_path: Path
    ) -> None:
        grid, arrays = _collapsed_mesh_arrays(tmp_path)
        np.testing.assert_allclose(arrays["cell_volumes"], grid.cell_volumes)
        np.testing.assert_allclose(arrays["cell_centers"], grid.cell_centers)
        np.testing.assert_allclose(
            arrays["cell_sizes"].prod(axis=1), arrays["cell_volumes"]
        )
        corners = arrays["cell_corners"]
        assert corners.shape == (grid.num_cells, 8, 3)
        np.testing.assert_allclose(corners[:, :, 2].min(axis=1), 0.0)
        np.testing.assert_allclose(corners[:, :, 2].max(axis=1), 0.1)
        np.testing.assert_allclose(
            np.ptp(corners, axis=1).prod(axis=1), arrays["cell_volumes"]
        )

    def test_collapsed_mesh_faces_match_collapsed_grid(
        self, tmp_path: Path
    ) -> None:
        grid, arrays = _collapsed_mesh_arrays(tmp_path)
        geometry = grid.background
        np.testing.assert_array_equal(
            arrays["internal_faces_owner"], grid.owner
        )
        np.testing.assert_array_equal(
            arrays["internal_faces_neighbour"], grid.neighbour
        )
        np.testing.assert_allclose(arrays["internal_faces_area"], grid.Sf)
        np.testing.assert_allclose(
            0.5 * (arrays["internal_faces_min"] + arrays["internal_faces_max"]),
            grid.face_centers,
        )
        np.testing.assert_array_equal(
            arrays["domain_bnd_faces_owner"], geometry.domain_bnd_owner
        )
        np.testing.assert_array_equal(
            arrays["domain_bnd_faces_dir"], geometry.domain_bnd_dir_id
        )
        np.testing.assert_allclose(
            arrays["domain_bnd_faces_area"], geometry.domain_bnd_Sf
        )

    def test_collapsed_mesh_cut_faces_match_collapsed_grid(
        self, tmp_path: Path
    ) -> None:
        grid, arrays = _collapsed_mesh_arrays(
            tmp_path, mesh_path=_plate(tmp_path)
        )
        assert int(grid.is_immersed.sum()) > 0
        np.testing.assert_array_equal(
            arrays["ap.is_immersed_face"], grid.is_immersed
        )
        np.testing.assert_allclose(
            arrays["ap.dist_owner_to_bnd"], grid.owner_side_face.dist
        )
        np.testing.assert_allclose(
            arrays["ap.dist_neighbour_to_bnd"], grid.neighbour_side_face.dist
        )
