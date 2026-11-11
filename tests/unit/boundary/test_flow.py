"""Boundary correction with flux-dependent inlet/outlet conditions."""

from __future__ import annotations

from collections.abc import Mapping

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.flow import (
    InletOutletBC,
    PressureInletOutletVelocityBC,
)
from gridfoam.boundary.conditions.types import BoundaryCondition
from gridfoam.boundary.correct import correct_boundary
from gridfoam.boundary.flow import correct_inlet_outlet
from gridfoam.core.fields.boundary import require_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import BoundaryKind, DomainBoundaryPatch, FaceSide
from gridfoam.utils.dimensions import (
    PhlowerDimensionTensor,
    dimless,
    dimVelocity,
    dimVolumetricFlux,
)

_X_MINUS = DomainBoundaryPatch.X_MINUS
_X_PLUS = DomainBoundaryPatch.X_PLUS
_EMPTY = (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS)
_SIGNS = [-1.0, 2.0, -0.5, 0.0]
_INFLOW = [True, False, True, False]


def _field(
    grid: AxisProjectedGrid,
    data: Tensor,
    overrides: Mapping[PatchName, BoundaryCondition],
    dimension: PhlowerDimensionTensor = dimless,
) -> CellField:
    """Field with zero gradient walls, empty z patches and ``overrides``."""
    conditions: dict[PatchName, BoundaryCondition] = {
        name: EmptyBC() if name in _EMPTY else ZeroGradientBC()
        for name in grid.patches
    }
    conditions.update(overrides)
    return CellField(grid, data, dimension).with_boundary_conditions(conditions)


def _phi(grid: AxisProjectedGrid, outlet: list[float]) -> FaceField:
    """Zero flux except ``outlet`` on the x+ faces."""
    phi = FaceField.zeros(grid, dimVolumetricFlux)
    patch = grid.patches[_X_PLUS][0]
    domain = phi.domain.clone()
    domain[patch.idx] = torch.tensor(
        outlet, dtype=grid.dtype, device=grid.device
    )
    return phi.with_boundary_side(patch.kind, patch.side, domain)


def _faces(field: CellField, name: PatchName = _X_PLUS) -> Tensor:
    patch = field.grid.patches[name][0]
    psi = require_boundary(field).psi
    return psi.boundary_side(BoundaryKind.DOMAIN, FaceSide.OWNER)[patch.idx]


def _scalar_field(grid: AxisProjectedGrid) -> CellField:
    data = grid.cell_centers[:, 1].clone()
    inlet = InletOutletBC(torch.tensor(5.0, dtype=grid.dtype))
    return _field(grid, data, {_X_PLUS: inlet})


class TestNumerics:
    def test_inlet_outlet_follows_flux_sign(self) -> None:
        grid = make_grid()
        field = _scalar_field(grid)
        corrected = correct_inlet_outlet(field, _phi(grid, _SIGNS))
        owner = field.data[grid.patches[_X_PLUS][0].adj_cells]
        expected = torch.where(torch.tensor(_INFLOW), 5.0, owner)
        torch.testing.assert_close(_faces(corrected), expected)

    @pytest.mark.parametrize(
        ("sign", "inflow"), [(-1.0, True), (1.0, False), (0.0, False)]
    )
    def test_uniform_flux_direction(self, sign: float, inflow: bool) -> None:
        grid = make_grid()
        field = _scalar_field(grid)
        corrected = correct_inlet_outlet(field, _phi(grid, [sign] * 4))
        values = require_boundary(corrected)
        patch = grid.patches[_X_PLUS][0]
        side = values.value_internal.boundary_side(
            BoundaryKind.DOMAIN, FaceSide.OWNER
        )
        assert side[patch.idx].tolist() == [0.0 if inflow else 1.0] * 4

    def test_local_conditions_are_corrected_too(self) -> None:
        grid = make_grid()
        field = _field(
            grid,
            grid.cell_centers[:, 1].clone(),
            {
                _X_PLUS: InletOutletBC(torch.tensor(5.0)),
                _X_MINUS: DirichletBC(torch.tensor(-2.0)),
            },
        )
        corrected = correct_inlet_outlet(field, _phi(grid, _SIGNS))
        assert _faces(corrected, _X_MINUS).tolist() == [-2.0] * 4

    def test_pressure_inlet_outlet_velocity(self) -> None:
        grid = make_grid()
        data = torch.tensor(
            [1.0, 2.0, 3.0], dtype=grid.dtype, device=grid.device
        ).expand(grid.num_cells, 3)
        field = _field(
            grid,
            data.clone(),
            {_X_PLUS: PressureInletOutletVelocityBC()},
            dimVelocity,
        )
        corrected = correct_inlet_outlet(field, _phi(grid, [-1.0] * 4))
        expected = torch.tensor([1.0, 0.0, 0.0], dtype=grid.dtype)
        torch.testing.assert_close(_faces(corrected), expected.expand(4, 3))

    def test_without_flux_conditions_matches_plain_correction(self) -> None:
        grid = make_grid()
        field = _field(
            grid,
            grid.cell_centers[:, 0].clone(),
            {_X_PLUS: DirichletBC(torch.tensor(1.0))},
        )
        flux = correct_inlet_outlet(field, _phi(grid, _SIGNS))
        plain = correct_boundary(field)
        torch.testing.assert_close(
            require_boundary(flux).psi.domain,
            require_boundary(plain).psi.domain,
        )

    def test_calculated_field_is_unchanged(self) -> None:
        grid = make_grid()
        plain = _field(grid, grid.cell_centers[:, 1].clone(), {})
        field = correct_boundary(plain) * 2.0
        assert correct_inlet_outlet(field, _phi(grid, _SIGNS)) is field


class TestErrorHandling:
    def test_inlet_outlet_vector_value_on_scalar(self) -> None:
        grid = make_grid()
        field = _field(
            grid,
            grid.cell_centers[:, 1].clone(),
            {_X_PLUS: InletOutletBC(torch.ones(3))},
        )
        with pytest.raises(ValueError):
            correct_inlet_outlet(field, _phi(grid, _SIGNS))

    def test_pressure_inlet_outlet_on_scalar(self) -> None:
        grid = make_grid()
        field = _field(
            grid,
            grid.cell_centers[:, 1].clone(),
            {_X_PLUS: PressureInletOutletVelocityBC()},
        )
        with pytest.raises(ValueError, match="vector field"):
            correct_inlet_outlet(field, _phi(grid, _SIGNS))


def _corrected_faces(grid: AxisProjectedGrid) -> Tensor:
    return _faces(correct_inlet_outlet(_scalar_field(grid), _phi(grid, _SIGNS)))


@pytest.mark.gpu
def test_correct_inlet_outlet_matches_cuda() -> None:
    assert_matches_cuda(_corrected_faces, make_grid())
