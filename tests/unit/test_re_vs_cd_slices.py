"""Compare solver fields on native cuts and exclude the solid from errors."""

from pathlib import Path

import numpy as np
import pytest
import pyvista as pv
from experiments.re_vs_cd import plot
from experiments.re_vs_cd.plotting import slices
from experiments.re_vs_cd.plotting.slices import (
    _find_final_openfoam_time,
    _gridfoam_samples,
)


def test_transient_times_are_not_indices(tmp_path: Path):
    for name in ("0", "0.15", "constant", "postProcessing"):
        (tmp_path / name).mkdir()
    (tmp_path / "cylinder_cells.pvd").write_text(
        '<VTKFile><Collection><DataSet timestep="0.15" '
        'file="cylinder_000006.vtu"/></Collection></VTKFile>'
    )
    assert _find_final_openfoam_time(tmp_path) == 0.15
    assert set(_gridfoam_samples(tmp_path, "cylinder")) == {0.15}


def test_mismatched_transient_snapshots_fail_before_reading(tmp_path: Path):
    (tmp_path / "0.2").mkdir()
    (tmp_path / "cylinder_cells.pvd").write_text(
        '<VTKFile><DataSet timestep="0.15" file="old.vtu"/></VTKFile>'
    )
    with pytest.raises(ValueError, match="Different final snapshot times"):
        slices._volumes(
            {
                "gridfoam": {
                    "path": tmp_path,
                    "mode": "PIMPLE",
                    "shape": "cylinder",
                },
                "openfoam": {"path": tmp_path},
            }
        )


def volume(
    n: int, pressure: float, u: tuple[float, float, float]
) -> pv.ImageData:
    grid = pv.ImageData(
        dimensions=(n + 1,) * 3, spacing=(2 / n,) * 3, origin=(-1, -1, -1)
    )
    grid.cell_data["p"] = np.full(grid.n_cells, pressure)
    grid.cell_data["U"] = np.tile(u, (grid.n_cells, 1))
    return grid


@pytest.mark.parametrize("plane,axis", [("xy", 1), ("xz", 2)])
def test_differences_on_nonmatching_meshes(plane: str, axis: int):
    gf = volume(8, -2.0, (3.0, 4.0, 0.0))
    of = volume(6, 1.0, (0.0, 0.0, -1.0))
    cuts = [slices._cut(mesh, plane) for mesh in (gf, of)]
    assert cuts[0].n_cells != cuts[1].n_cells
    fields = slices._point_fields(gf), slices._point_fields(of)
    delta = slices._differences(fields, axis, (-1, 1, -1, 1), circular=True)
    for field, expected in (("p", 3.0), ("speed", 4.0)):
        values = delta[field]
        assert np.isnan(values[values.shape[0] // 2, values.shape[1] // 2])
        assert np.isfinite(values[0, 0])
        np.testing.assert_allclose(values[np.isfinite(values)], expected)


@pytest.mark.parametrize("axis", [1, 2])
def test_linear_fields_match_across_disconnected_and_shared_cells(axis: int):
    """Different 3D meshes representing one linear field must agree."""
    base = volume(8, 0.0, (0.0, 0.0, 0.0)).cast_to_unstructured_grid()
    # Reproduce a gridfoam VTU with separate vertices for every cell.
    cells = base.cells.reshape(-1, 9).copy()
    points = base.points[cells[:, 1:].ravel()]
    cells[:, 1:] = np.arange(len(points)).reshape(-1, 8)
    gf = pv.UnstructuredGrid(cells, base.celltypes, points)
    of = volume(6, 0.0, (0.0, 0.0, 0.0))
    for mesh in (gf, of):
        mesh.translate((2.0, 0.0, 0.0), inplace=True)
        x, y, z = mesh.cell_centers().points.T
        mesh.cell_data["p"] = x + 2 * y + 3 * z
        mesh.cell_data["U"] = np.column_stack((x - 2, y, z))
    gf = slices._gridfoam_fluid(gf, "sphere")
    assert gf.n_points == 9**3
    fields = slices._point_fields(gf), slices._point_fields(of)
    # Stay one cell away from the outer boundary on both meshes.
    delta = slices._differences(fields, axis, (1.4, 2.6, -0.25, 0.25), True)
    for values in delta.values():
        np.testing.assert_allclose(values, 0, atol=1e-6)


@pytest.mark.parametrize("shape", ["sphere", "cube", "cylinder"])
def test_immersed_cells_cannot_contaminate_wall_vertices(shape: str):
    gf = volume(8, 1.0, (1.0, 0.0, 0.0))
    x, y, z = gf.cell_centers().points.T
    # All three solids include this cell next to the upstream wall.
    inside = (x == -0.375) & (y == 0.125) & (z == 0.125)
    assert inside.sum() == 1
    gf.cell_data["p"][inside] = 1e6
    gf.cell_data["U"][inside] = 1e6
    fluid = slices._gridfoam_fluid(gf, shape)
    fields = slices._point_fields(fluid)
    assert fluid.find_containing_cell([-0.375, 0.125, 0.125]) == -1
    np.testing.assert_allclose(fields.point_data["p"], 1)
    np.testing.assert_allclose(
        np.linalg.norm(fields.point_data["U"], axis=1), 1
    )


def test_probe_uses_reader_vertices_and_masks_points_outside_either_mesh():
    gf = volume(8, 1.0, (1.0, 0.0, 0.0))
    of = volume(6, 2.0, (2.0, 0.0, 0.0))
    of.translate((0.1, 0, 0), inplace=True)
    of.point_data["p"] = np.full(of.n_points, 4.0)
    of.point_data["U"] = np.tile([3.0, 4.0, 0.0], (of.n_points, 1))
    fields = slices._point_fields(gf), slices._point_fields(of)
    delta = slices._differences(fields, 1, (-1, 1.1, 0.6, 0.7), False)
    for field, expected in (("p", 3.0), ("speed", 4.0)):
        assert np.isnan(delta[field][:, [0, -1]]).all()
        np.testing.assert_allclose(delta[field][:, 360], expected)
    np.testing.assert_allclose(of.cell_data["p"], 2)


def test_slice_cli_exports_native_meshes_and_pressure_speed_panels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gf = volume(8, -2.0, (3.0, 4.0, 0.0))
    of = volume(6, 1.0, (0.0, 0.0, -1.0))
    monkeypatch.setattr(slices, "_volumes", lambda _: (gf, of, None))
    runs = [
        {
            "shape": "cylinder",
            "solver": solver,
            "mesh": "medium",
            "mode": "SIMPLE",
            "re": 20,
            "cd": 2.0,
        }
        for solver in ("gridfoam", "openfoam")
    ]
    monkeypatch.setattr(plot, "load_runs", lambda *args: runs)
    plot.main(
        [
            "slices",
            "--output",
            str(tmp_path),
            "--plane",
            "xy",
            "xz",
            "--show-edges",
            "--save-slices",
        ]
    )
    folder = tmp_path / "plots/medium/slices"
    for plane in ("xy", "xz"):
        stem = f"cylinder_re_20_{plane}"
        assert (folder / f"{stem}.png").stat().st_size > 0
        mesh = pv.read(folder / f"{stem}_gridfoam.vtp")
        assert isinstance(mesh, pv.PolyData)
        assert mesh.find_containing_cell([0, 0, 0]) == -1
        np.testing.assert_allclose(mesh.cell_data["speed"], 5)
        assert (folder / f"{stem}_openfoam.vtp").is_file()
