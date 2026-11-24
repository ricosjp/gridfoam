"""Collapsing a refined one-cell-thick mesh back into a 2-D mesh.

Fluxel refines isotropically, so a refined box in a ``(n, n, 1)`` mesh is
also split along ``z``.  ``collapse_empty_axes`` merges every stack into
one cell spanning the thickness, so the result is the quadtree mesh
OpenFOAM would use for a 2-D case.
"""

from __future__ import annotations

from pathlib import Path

import fluxel
import numpy as np
import pytest
import pyvista as pv
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import EmptyBC, ZeroGradientBC
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.operators.grad import grad
from gridfoam.io.snapshot import write_fluxel_mesh_snapshot
from gridfoam.meta.config import OutputConfig
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import DomainBoundaryPatch, GradScheme
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless

_Z = (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS)
_CENTRAL_BOX = [((0.25, 0.25, 0.0), (0.75, 0.75, 0.1), 1)]


def _refined(
    *, empty: tuple[DomainBoundaryPatch, ...] = _Z
) -> AxisProjectedGrid:
    """``8 x 8 x 1`` root mesh with the central quarter refined once."""
    return make_grid(
        (8, 8, 1),
        empty=empty,
        target_level=1,
        refinement_regions=_CENTRAL_BOX,
    )


def _linear_gradient(grid: AxisProjectedGrid) -> Tensor:
    """Gauss linear gradient of ``x + 2 y`` with zero-gradient sides."""
    patches: dict[PatchName, BoundaryCondition] = {
        patch: EmptyBC() if patch in _Z else ZeroGradientBC()
        for patch in DomainBoundaryPatch
    }
    centers = grid.cell_centers
    field = correct_boundary(
        CellField(
            grid,
            centers[:, 0] + 2.0 * centers[:, 1],
            dimless,
            name=field_name("q"),
        ).with_boundary_conditions(patches)
    )
    return grad(field, GradScheme.GAUSS_LINEAR)


def _collapsed_volumes(grid: AxisProjectedGrid) -> Tensor:
    return (
        _refined(empty=()).to(grid.device).collapse_empty_axes(_Z).cell_volumes
    )


class TestErrorHandling:
    """Meshes that are not the extrusion of a 2-D mesh are rejected."""

    def test_refinement_through_part_of_the_thickness(self) -> None:
        grid = make_grid(
            (8, 8, 1),
            empty=(),
            target_level=2,
            refinement_regions=[((0.25, 0.25, 0.0), (0.75, 0.75, 0.02), 2)],
        )
        with pytest.raises(ValueError, match="varies along the empty"):
            grid.collapse_empty_axes(_Z)

    def test_surface_that_is_not_extruded(self, tmp_path: Path) -> None:
        path = tmp_path / "sphere.stl"
        pv.Sphere(radius=0.03, center=(0.5, 0.5, 0.05)).save(path)
        grid = make_grid((8, 8, 1), empty=(), target_level=2, mesh_path=path)
        with pytest.raises(ValueError, match="empty"):
            grid.collapse_empty_axes(_Z)


class TestNumerics:
    """Cell counts, geometry, operators and the map back to Fluxel."""

    def test_uniform_mesh_is_left_alone(self) -> None:
        grid = make_grid((4, 4, 1), empty=())
        assert grid.collapse_empty_axes(_Z) is grid
        assert grid.with_empty_patches(_Z).collapse_map is None

    def test_one_sided_empty_does_not_collapse(self) -> None:
        grid = _refined(empty=())
        assert grid.collapse_empty_axes(_Z[:1]) is grid

    def test_stacks_become_quadtree_cells(self) -> None:
        original = _refined(empty=())
        grid = original.collapse_empty_axes(_Z)
        # 48 coarse cells and 16 x 4 fine cells, one layer thick.
        assert original.num_cells == 48 + 16 * 8
        assert grid.num_cells == 48 + 16 * 4
        assert not bool((grid._geometry.axis == 2).any())
        torch.testing.assert_close(
            grid.cell_volumes.sum(), original.cell_volumes.sum()
        )
        torch.testing.assert_close(
            grid.cell_centers[:, 2],
            torch.full((grid.num_cells,), 0.05, dtype=grid.dtype),
        )

    def test_map_sends_each_stack_onto_its_column(self) -> None:
        original = _refined(empty=())
        grid = original.collapse_empty_axes(_Z)
        assert grid.collapse_map is not None
        source = grid.collapse_map.cells
        assert source.shape == (original.num_cells,)
        torch.testing.assert_close(
            grid.cell_centers[source, :2], original.cell_centers[:, :2]
        )
        torch.testing.assert_close(
            torch.zeros(grid.num_cells, dtype=grid.dtype).index_add(
                0, source, original.cell_volumes
            ),
            grid.cell_volumes,
        )

    def test_merged_faces_keep_the_total_area(self) -> None:
        original = _refined(empty=())
        grid = original.collapse_empty_axes(_Z)
        for axis in (0, 1):
            before = original.Sf[original._geometry.axis == axis, axis].sum()
            after = grid.Sf[grid._geometry.axis == axis, axis].sum()
            torch.testing.assert_close(after, before)
        torch.testing.assert_close(
            grid._geometry.domain_bnd_Sf.abs().sum(dim=0),
            original._geometry.domain_bnd_Sf.abs().sum(dim=0),
        )

    def test_hanging_faces_have_no_spanwise_offset(self) -> None:
        grid = _refined()
        internal = grid.internal
        assert internal.num_hanging_faces > 0
        torch.testing.assert_close(
            internal.hang_move_O[:, 2],
            torch.zeros_like(internal.hang_move_O[:, 2]),
        )
        torch.testing.assert_close(
            internal.hang_move_N[:, 2],
            torch.zeros_like(internal.hang_move_N[:, 2]),
        )

    def test_gauss_gradient_has_no_spanwise_component(self) -> None:
        """Before collapsing, the empty faces left ``d/dz`` near 17."""
        gradient = _linear_gradient(_refined())
        torch.testing.assert_close(
            gradient[:, 2], torch.zeros_like(gradient[:, 2])
        )

    def test_gauss_gradient_of_a_linear_field_away_from_levels(self) -> None:
        grid = _refined()
        gradient = _linear_gradient(grid)
        centers = grid.cell_centers
        inside = ((centers[:, :2] > 0.15) & (centers[:, :2] < 0.85)).all(dim=1)
        away = inside & ~grid.internal.hang_cell_mask
        expected = torch.tensor([1.0, 2.0, 0.0], dtype=grid.dtype)
        torch.testing.assert_close(
            gradient[away], expected.expand(int(away.sum()), 3)
        )

    def test_extruded_surface_keeps_its_cut_faces(self, tmp_path: Path) -> None:
        path = tmp_path / "plate.stl"
        pv.Plane(
            center=(0.53, 0.5, 0.05),
            direction=(1, 0, 0),
            i_size=0.3,
            j_size=0.4,
        ).triangulate().save(path)
        original = make_grid(
            (8, 8, 1),
            empty=(),
            target_level=1,
            mesh_path=path,
        )
        assert bool((original._geometry.axis == 2).any())
        grid = original.collapse_empty_axes(_Z)
        assert 0 < int(grid.is_immersed.sum()) < int(original.is_immersed.sum())
        side = grid.owner_side_face
        assert side.dist.shape == (int(grid.is_immersed.sum()),)
        cut = grid.Sf[grid.is_immersed]
        torch.testing.assert_close(
            cut[:, 0].abs().sum(),
            original.Sf[original.is_immersed][:, 0].abs().sum(),
        )

    def test_collapsed_grid_moves_with_its_map(self) -> None:
        grid = _refined()
        moved = grid.to("cpu")
        assert moved.collapse_map is not None and grid.collapse_map is not None
        torch.testing.assert_close(
            moved.collapse_map.cells, grid.collapse_map.cells
        )

    @pytest.mark.gpu
    def test_volumes_match_cuda(self) -> None:
        assert_matches_cuda(_collapsed_volumes, _refined(empty=()))


class TestMeshArrays:
    """Saved mesh arrays describe the merged mesh the grid was solved on."""

    @staticmethod
    def _saved(
        tmp_path: Path, *, mesh_path: Path | None = None
    ) -> tuple[AxisProjectedGrid, dict[str, np.ndarray]]:
        manager = fluxel.FluxelManager(
            fluxel.BoundingBox((0.0, 0.0, 0.0), (1.0, 1.0, 0.1)), (8, 8, 1), 0
        )
        mesh = manager.build_axis_projected_mesh(
            None if mesh_path is None else str(mesh_path), 1, _CENTRAL_BOX
        )
        grid = AxisProjectedGrid.create(
            mesh, dtype=torch.float64, device=torch.device("cpu")
        ).collapse_empty_axes(_Z)
        output = OutputConfig(output_dir=tmp_path, base_name="run")
        path = write_fluxel_mesh_snapshot(
            output, mesh, 0, collapse=grid.collapse_map
        )
        with np.load(path) as payload:
            return grid, {name: np.array(payload[name]) for name in payload}

    def test_cells_match_the_grid(self, tmp_path: Path) -> None:
        grid, arrays = self._saved(tmp_path)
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

    def test_faces_match_the_grid(self, tmp_path: Path) -> None:
        grid, arrays = self._saved(tmp_path)
        geometry = grid._geometry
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

    def test_cut_faces_match_the_grid(self, tmp_path: Path) -> None:
        path = tmp_path / "plate.stl"
        pv.Plane(
            center=(0.53, 0.5, 0.05),
            direction=(1, 0, 0),
            i_size=0.3,
            j_size=0.4,
        ).triangulate().save(path)
        grid, arrays = self._saved(tmp_path, mesh_path=path)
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

    def test_two_collapsed_axes_compose(self) -> None:
        """A refined 1-D rod collapses along ``y`` and then ``z``."""
        grid = make_grid(
            (8, 1, 1),
            upper=(1.0, 0.1, 0.1),
            empty=(),
            target_level=1,
            refinement_regions=[((0.25, 0.0, 0.0), (0.75, 0.1, 0.1), 1)],
        )
        empty = (
            DomainBoundaryPatch.Y_MINUS,
            DomainBoundaryPatch.Y_PLUS,
            *_Z,
        )
        rod = grid.collapse_empty_axes(empty)
        assert rod.num_cells == 4 + 4 * 2
        assert rod.collapse_map is not None
        assert rod.collapse_map.axes == (1, 2)
        torch.testing.assert_close(
            torch.zeros(rod.num_cells, dtype=rod.dtype).index_add(
                0, rod.collapse_map.cells, grid.cell_volumes
            ),
            rod.cell_volumes,
        )
