"""Wall patch discovery and mesh-wave wall distance."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import immersed_plane_grid, make_grid
from torch import Tensor

from gridfoam.algorithm.support.wall_distance import (
    wall_distance,
    wall_patch_names,
)
from gridfoam.boundary.conditions.basic import (
    EmptyBC,
    NoSlipBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.conditions.wall import (
    EpsilonWallFunctionBC,
    NutKWallFunctionBC,
)
from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.meta.field_names import FieldName, field_name
from gridfoam.utils.dimensions import dimless, dimVelocity

_P = DomainBoundaryPatch


def _field(
    grid: AxisProjectedGrid,
    walls: dict[PatchName, BoundaryCondition],
    component_shape: tuple[int, ...] = (),
) -> CellField:
    conditions: dict[PatchName, BoundaryCondition] = {
        name: EmptyBC() if name in (_P.Z_MINUS, _P.Z_PLUS) else ZeroGradientBC()
        for name in grid.patches
    }
    conditions.update(walls)
    dimension = dimVelocity if component_shape else dimless
    return CellField.zeros(
        grid, dimension, component_shape, boundary_conditions=conditions
    )


class TestNumerics:
    def test_wall_patch_names_are_the_union_over_fields(self) -> None:
        grid = make_grid()
        fields: dict[FieldName, CellField] = {
            field_name("U"): _field(grid, {_P.Y_MINUS: NoSlipBC()}, (3,)),
            field_name("nut"): _field(grid, {_P.Y_PLUS: NutKWallFunctionBC()}),
            field_name("epsilon"): _field(
                grid, {_P.Y_PLUS: EpsilonWallFunctionBC()}
            ),
            field_name("p"): CellField.zeros(grid, dimless),
        }
        assert wall_patch_names(fields) == frozenset({_P.Y_MINUS, _P.Y_PLUS})

    def test_no_wall_conditions_give_no_wall_patches(self) -> None:
        grid = make_grid()
        fields = {field_name("p"): _field(grid, {})}
        assert wall_patch_names(fields) == frozenset()

    @pytest.mark.parametrize(
        ("patches", "axis", "two_sided"),
        [
            ((_P.Y_MINUS,), 1, False),
            ((_P.X_MINUS,), 0, False),
            ((_P.Y_MINUS, _P.Y_PLUS), 1, True),
            ((_P.X_MINUS, _P.X_PLUS), 0, True),
        ],
    )
    def test_plane_walls_give_distance_to_nearest_plane(
        self,
        patches: tuple[DomainBoundaryPatch, ...],
        axis: int,
        two_sided: bool,
    ) -> None:
        grid = make_grid()
        coordinate = grid.cell_centers[:, axis]
        expected = (
            torch.minimum(coordinate, 1.0 - coordinate)
            if two_sided
            else coordinate
        )
        torch.testing.assert_close(wall_distance(grid, patches), expected)

    def test_corner_takes_the_nearest_wall(self) -> None:
        grid = make_grid()
        distance = wall_distance(grid, [_P.X_MINUS, _P.Y_MINUS])
        expected = torch.minimum(
            grid.cell_centers[:, 0], grid.cell_centers[:, 1]
        )
        torch.testing.assert_close(distance, expected)

    def test_patch_order_does_not_change_the_distance(self) -> None:
        grid = make_grid()
        torch.testing.assert_close(
            wall_distance(grid, [_P.Y_PLUS, _P.X_MINUS]),
            wall_distance(grid, [_P.X_MINUS, _P.Y_PLUS]),
        )


class TestErrorHandling:
    def test_origins_cannot_cross_an_immersed_wall(
        self, tmp_path: Path
    ) -> None:
        grid = immersed_plane_grid(tmp_path, 8, 0.5)
        with pytest.raises(ValueError, match="every grid component"):
            wall_distance(grid, [_P.X_MINUS])

    def test_unknown_patch_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="not on the grid"):
            wall_distance(make_grid(), ["inlet"])

    def test_empty_patch_list_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="at least one wall face"):
            wall_distance(make_grid(), [])


def _distance(grid: AxisProjectedGrid) -> Tensor:
    return wall_distance(grid, [_P.Y_MINUS, _P.X_PLUS])


@pytest.mark.gpu
def test_wall_distance_matches_cuda() -> None:
    assert_matches_cuda(_distance, make_grid())
