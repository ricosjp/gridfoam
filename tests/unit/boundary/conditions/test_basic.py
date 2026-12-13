"""Elementary boundary conditions evaluated on one domain patch."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import immersed_plane_grid, make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import (
    CalculatedBC,
    DirichletBC,
    EmptyBC,
    NeumannBC,
    NoSlipBC,
    SlipBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.helpers import blend_boundary
from gridfoam.boundary.conditions.interfaces import (
    BoundaryCondition,
    LocalBoundaryCondition,
)
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.utils.dimensions import dimless

_X_MINUS = DomainBoundaryPatch.X_MINUS
_X_PLUS = DomainBoundaryPatch.X_PLUS
_EMPTY = (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS)


def _field(
    grid: AxisProjectedGrid,
    data: Tensor,
    overrides: Mapping[PatchName, BoundaryCondition] | None = None,
) -> CellField:
    """Field with zero gradient walls, empty z patches and ``overrides``."""
    conditions: dict[PatchName, BoundaryCondition] = {
        name: EmptyBC() if name in _EMPTY else ZeroGradientBC()
        for name in grid.patches
    }
    conditions.update(overrides or {})
    field = CellField(grid, data, dimless)
    return field.with_boundary_conditions(conditions)


def _patch(grid: IGrid, name: PatchName = _X_PLUS) -> PatchFaces:
    return grid.patches[name][0]


def _ramp(grid: AxisProjectedGrid, shape: tuple[int, ...] = ()) -> Tensor:
    x = grid.cell_centers[:, 0] + 2.0 * grid.cell_centers[:, 1]
    if not shape:
        return x
    count = int(torch.tensor(shape).prod())
    scale = torch.arange(1, count + 1, dtype=grid.dtype, device=grid.device)
    return (x[:, None] * scale).reshape(grid.num_cells, *shape)


def _face(field: CellField, condition: LocalBoundaryCondition) -> Tensor:
    patch = _patch(field.grid)
    fraction, ref_v, ref_g = condition.evaluate(field, patch)
    return blend_boundary(field, patch, fraction, ref_v, ref_g)


class TestNumerics:
    @pytest.mark.parametrize("shape", [(), (3,)])
    def test_dirichlet_uniform_value_fixes_face(
        self, shape: tuple[int, ...]
    ) -> None:
        grid = make_grid()
        field = _field(grid, _ramp(grid, shape))
        value = torch.full(shape, 2.5, dtype=grid.dtype)
        fraction, ref_v, ref_g = DirichletBC(value).evaluate(
            field, _patch(grid)
        )
        assert fraction.tolist() == [1.0] * 4
        torch.testing.assert_close(ref_v, value.expand(4, *shape))
        torch.testing.assert_close(ref_g, torch.zeros_like(ref_v))

    def test_dirichlet_per_face_value_is_cast_to_grid_dtype(self) -> None:
        grid = make_grid()
        field = _field(grid, _ramp(grid))
        value = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
        face = _face(field, DirichletBC(value))
        assert face.dtype == grid.dtype
        torch.testing.assert_close(face, value.to(grid.dtype))

    @pytest.mark.parametrize("gradient", [0.0, 1.5, -4.0])
    def test_neumann_face_adds_gradient_times_distance(
        self, gradient: float
    ) -> None:
        grid = make_grid()
        data = _ramp(grid)
        field = _field(grid, data)
        patch = _patch(grid)
        face = _face(field, NeumannBC(torch.tensor(gradient)))
        expected = data[patch.adj_cells] + patch.mag_d * gradient
        torch.testing.assert_close(face, expected)

    @pytest.mark.parametrize("shape", [(), (3,)])
    def test_neumann_on_tilted_cut_face_projects_gradient(
        self, tmp_path: Path, shape: tuple[int, ...]
    ) -> None:
        grid = immersed_plane_grid(tmp_path, 8, 0.3)
        patch = grid.patches["_default"][0]
        # Turned 60 degrees from the face axis x: |n . e_x| = 1/2.
        normal = torch.tensor(
            [0.5, math.sqrt(3.0) / 2.0, 0.0], dtype=grid.dtype
        )
        tilted = replace(patch, wall_normal=normal.expand(patch.num_faces, 3))
        field = _field(grid, _ramp(grid, shape))
        gradient = torch.full(shape, 2.0, dtype=grid.dtype)
        _, _, ref_g = NeumannBC(gradient).evaluate(field, tilted)
        torch.testing.assert_close(ref_g, torch.full_like(ref_g, 1.0))

    @pytest.mark.parametrize("condition", [ZeroGradientBC(), EmptyBC()])
    @pytest.mark.parametrize("shape", [(), (3,), (3, 3)])
    def test_zero_gradient_and_empty_copy_cell_value(
        self, condition: LocalBoundaryCondition, shape: tuple[int, ...]
    ) -> None:
        grid = make_grid()
        data = _ramp(grid, shape)
        field = _field(grid, data)
        fraction, ref_v, ref_g = condition.evaluate(field, _patch(grid))
        assert fraction.shape == (4,)
        assert not bool(fraction.any())
        assert ref_v.shape == ref_g.shape == (4, *shape)
        torch.testing.assert_close(
            _face(field, condition), data[_patch(grid).adj_cells]
        )

    def test_calculated_without_stored_boundary_uses_its_value(self) -> None:
        grid = make_grid()
        field = _field(grid, _ramp(grid))
        face = _face(field, CalculatedBC(torch.tensor(7.0)))
        torch.testing.assert_close(face, torch.full_like(face, 7.0))

    def test_calculated_keeps_stored_face_value_over_its_own(self) -> None:
        grid = make_grid()
        stored = CalculatedBC(torch.tensor(3.0))
        field = correct_boundary(_field(grid, _ramp(grid), {_X_PLUS: stored}))
        face = _face(field, CalculatedBC(torch.tensor(9.0)))
        torch.testing.assert_close(face, torch.full_like(face, 3.0))

    def test_no_slip_fixes_zero_vector(self) -> None:
        grid = make_grid()
        field = _field(grid, _ramp(grid, (3,)))
        fraction, ref_v, ref_g = NoSlipBC().evaluate(field, _patch(grid))
        assert bool((fraction == 1.0).all())
        assert not bool(ref_v.any()) and not bool(ref_g.any())
        assert not bool(_face(field, NoSlipBC()).any())

    def test_slip_scalar_fixes_cell_value(self) -> None:
        grid = make_grid()
        data = _ramp(grid)
        field = _field(grid, data)
        patch = _patch(grid)
        fraction, ref_v, ref_g = SlipBC().evaluate(field, patch)
        assert bool((fraction == 1.0).all())
        torch.testing.assert_close(ref_v, data[patch.adj_cells])
        assert not bool(ref_g.any())

    @pytest.mark.parametrize(
        ("name", "axis"),
        [
            (_X_PLUS, 0),
            (_X_MINUS, 0),
            (DomainBoundaryPatch.Y_MINUS, 1),
        ],
    )
    def test_slip_vector_removes_normal_component(
        self, name: DomainBoundaryPatch, axis: int
    ) -> None:
        grid = make_grid()
        data = _ramp(grid, (3,))
        field = _field(grid, data)
        patch = _patch(grid, name)
        fraction, ref_v, ref_g = SlipBC().evaluate(field, patch)
        expected_fraction = torch.zeros(3, dtype=grid.dtype)
        expected_fraction[axis] = 1.0
        torch.testing.assert_close(fraction, expected_fraction.expand(4, 3))
        face = blend_boundary(field, patch, fraction, ref_v, ref_g)
        expected = data[patch.adj_cells].clone()
        expected[:, axis] = 0.0
        torch.testing.assert_close(face, expected)

    def test_slip_tensor_mirror_zeroes_normal_shear(self) -> None:
        grid = make_grid()
        data = _ramp(grid, (3, 3))
        field = _field(grid, data)
        patch = _patch(grid)
        fraction, ref_v, ref_g = SlipBC().evaluate(field, patch)
        face = blend_boundary(field, patch, fraction, ref_v, ref_g)
        internal = data[patch.adj_cells]
        expected = internal.clone()
        expected[:, 0, 1:] = 0.0
        expected[:, 1:, 0] = 0.0
        torch.testing.assert_close(face, expected)
        assert fraction.shape == (4, 3, 3)


class TestErrorHandling:
    @pytest.mark.parametrize(
        "condition",
        [
            DirichletBC(torch.ones(2)),
            NeumannBC(torch.ones(3)),
            CalculatedBC(torch.ones(5)),
        ],
    )
    def test_value_shape_mismatch_raises(
        self, condition: LocalBoundaryCondition
    ) -> None:
        grid = make_grid()
        field = _field(grid, _ramp(grid))
        with pytest.raises(ValueError, match="does not match"):
            condition.evaluate(field, _patch(grid))

    def test_no_slip_rejects_scalar_field(self) -> None:
        grid = make_grid()
        with pytest.raises(ValueError, match="vector"):
            NoSlipBC().evaluate(_field(grid, _ramp(grid)), _patch(grid))

    def test_slip_rejects_unsupported_component_shape(self) -> None:
        grid = make_grid()
        field = _field(grid, _ramp(grid, (2,)))
        with pytest.raises(ValueError, match="slip supports"):
            SlipBC().evaluate(field, _patch(grid))


def _slip_face(grid: AxisProjectedGrid) -> Tensor:
    return _face(_field(grid, _ramp(grid, (3,))), SlipBC())


@pytest.mark.gpu
def test_slip_matches_cuda() -> None:
    assert_matches_cuda(_slip_face, make_grid())
