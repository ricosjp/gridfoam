"""Predicted velocity constrained by the velocity boundary."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.algorithm.support.hby_a import constrain_hby_a
from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    NoSlipBC,
    SlipBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.flow import InletOutletBC
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.correct import correct_inlet_outlet
from gridfoam.core.fields.boundary import require_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import BoundaryKind, DomainBoundaryPatch, FaceSide
from gridfoam.meta.field_names import HBY_A, VELOCITY
from gridfoam.utils.dimensions import dimVelocity, dimVolumetricFlux

_P = DomainBoundaryPatch
_INLET = (1.0, 0.0, 0.0)


def _velocity(
    grid: AxisProjectedGrid, x_plus: BoundaryCondition | None = None
) -> CellField:
    """Corrected velocity: inlet x-, walls on y, empty z."""
    conditions: dict[PatchName, BoundaryCondition] = {
        _P.X_MINUS: DirichletBC(torch.tensor(_INLET)),
        _P.X_PLUS: x_plus or ZeroGradientBC(),
        _P.Y_MINUS: NoSlipBC(),
        _P.Y_PLUS: NoSlipBC(),
        _P.Z_MINUS: EmptyBC(),
        _P.Z_PLUS: EmptyBC(),
    }
    data = torch.full(
        (grid.num_cells, 3), 0.5, dtype=grid.dtype, device=grid.device
    )
    field = CellField(grid, data, dimVelocity, name=VELOCITY)
    field = field.with_boundary_conditions(conditions)
    return correct_inlet_outlet(field, FaceField.zeros(grid, dimVolumetricFlux))


def _predicted(grid: AxisProjectedGrid) -> Tensor:
    x, y = grid.cell_centers[:, 0], grid.cell_centers[:, 1]
    return torch.stack([x + y, 2.0 * y, x * y], dim=1)


def _faces(field: CellField, name: PatchName) -> Tensor:
    patch = field.grid.patches[name][0]
    psi = require_boundary(field).psi
    return psi.boundary_side(BoundaryKind.DOMAIN, FaceSide.OWNER)[patch.idx]


def _owner(grid: AxisProjectedGrid, values: Tensor, name: PatchName) -> Tensor:
    return values[grid.patches[name][0].adj_cells]


class TestNumerics:
    def test_internal_values_name_and_dimension(self) -> None:
        grid = make_grid()
        hby_a = _predicted(grid)
        field = constrain_hby_a(hby_a, _velocity(grid))
        assert field.name == HBY_A
        assert field.dimension == dimVelocity
        torch.testing.assert_close(field.data, hby_a)

    @pytest.mark.parametrize(
        ("name", "expected"),
        [(_P.X_MINUS, _INLET), (_P.Y_MINUS, (0.0, 0.0, 0.0))],
    )
    def test_fixed_value_patches_copy_velocity_boundary(
        self, name: DomainBoundaryPatch, expected: tuple[float, ...]
    ) -> None:
        grid = make_grid()
        field = constrain_hby_a(_predicted(grid), _velocity(grid))
        target = torch.tensor(expected, dtype=grid.dtype).expand(4, 3)
        torch.testing.assert_close(_faces(field, name), target)

    @pytest.mark.parametrize("name", [_P.X_PLUS, _P.Z_PLUS])
    def test_assignable_patches_take_owner_cell_value(
        self, name: DomainBoundaryPatch
    ) -> None:
        grid = make_grid()
        hby_a = _predicted(grid)
        field = constrain_hby_a(hby_a, _velocity(grid))
        torch.testing.assert_close(
            _faces(field, name), _owner(grid, hby_a, name)
        )

    def test_inlet_outlet_patch_takes_owner_cell_value(self) -> None:
        grid = make_grid()
        hby_a = _predicted(grid)
        inlet = InletOutletBC(torch.tensor([9.0, 0.0, 0.0]))
        velocity = _velocity(grid, inlet)
        field = constrain_hby_a(hby_a, velocity)
        torch.testing.assert_close(
            _faces(field, _P.X_PLUS), _owner(grid, hby_a, _P.X_PLUS)
        )

    def test_slip_patch_copies_velocity_boundary(self) -> None:
        grid = make_grid()
        velocity = _velocity(grid, SlipBC())
        field = constrain_hby_a(_predicted(grid), velocity)
        torch.testing.assert_close(
            _faces(field, _P.X_PLUS), _faces(velocity, _P.X_PLUS)
        )

    def test_boundary_coefficients_are_zero_gradient(self) -> None:
        """Even on a fixed-value wall the stored coefficients are ``1``."""
        grid = make_grid()
        field = constrain_hby_a(_predicted(grid), _velocity(grid))
        patch = grid.patches[_P.Y_MINUS][0]
        coefficients = require_boundary(field).value_internal
        side = coefficients.boundary_side(BoundaryKind.DOMAIN, FaceSide.OWNER)
        assert side[patch.idx].tolist() == [[1.0] * 3] * 4


class TestErrorHandling:
    @pytest.mark.untyped_input
    def test_shape_mismatch_is_rejected(self) -> None:
        grid = make_grid()
        with pytest.raises(ValueError, match="does not match"):
            constrain_hby_a(torch.zeros(grid.num_cells, 2), _velocity(grid))

    def test_velocity_without_corrected_boundary_is_rejected(self) -> None:
        grid = make_grid()
        velocity = _velocity(grid)
        uncorrected = velocity.with_data(velocity.data)
        with pytest.raises(ValueError, match="has no corrected boundary"):
            constrain_hby_a(_predicted(grid), uncorrected)


def _constrained(grid: AxisProjectedGrid) -> Tensor:
    field = constrain_hby_a(_predicted(grid), _velocity(grid))
    return require_boundary(field).psi.domain


@pytest.mark.gpu
def test_constrain_hby_a_matches_cuda() -> None:
    assert_matches_cuda(_constrained, make_grid())
