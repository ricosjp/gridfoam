"""Pressure boundary update from the predicted flux."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.algorithm.support.pressure import constrain_pressure
from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.flow import (
    FixedFluxPressureBC,
    InletOutletBC,
    TotalPressureBC,
)
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.boundary import require_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import BoundaryKind, DomainBoundaryPatch, FaceSide
from gridfoam.utils.dimensions import (
    PhlowerDimensionTensor,
    dimKinematicPressure,
    dimless,
    dimTime,
    dimVelocity,
    dimVolumetricFlux,
)

_X_PLUS = DomainBoundaryPatch.X_PLUS
_EMPTY = (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS)
_PREDICTED = [0.1, 0.0, 0.05, -0.05]


def _field(
    grid: AxisProjectedGrid,
    value: float | list[float],
    dimension: PhlowerDimensionTensor,
    x_plus: BoundaryCondition | None = None,
) -> CellField:
    """Uniform field with zero gradient walls and empty z patches."""
    conditions: dict[PatchName, BoundaryCondition] = {
        name: EmptyBC() if name in _EMPTY else ZeroGradientBC()
        for name in grid.patches
    }
    if x_plus is not None:
        conditions[_X_PLUS] = x_plus
    tensor = torch.tensor(value, dtype=grid.dtype, device=grid.device)
    data = tensor.expand(grid.num_cells, *tensor.shape).clone()
    return CellField(grid, data, dimension).with_boundary_conditions(conditions)


def _phi(grid: AxisProjectedGrid, outlet: list[float]) -> FaceField:
    phi = FaceField.zeros(grid, dimVolumetricFlux)
    domain = phi.domain.clone()
    domain[grid.patches[_X_PLUS][0].idx] = torch.tensor(
        outlet, dtype=grid.dtype, device=grid.device
    )
    return phi.with_boundary_side(BoundaryKind.DOMAIN, FaceSide.OWNER, domain)


def _velocity(grid: AxisProjectedGrid) -> CellField:
    inlet = DirichletBC(torch.tensor([1.0, 0.0, 0.0]))
    return correct_boundary(_field(grid, [1.0, 0.0, 0.0], dimVelocity, inlet))


def _r_at_u(grid: AxisProjectedGrid) -> CellField:
    return correct_boundary(_field(grid, 4.0, dimTime))


def _x_plus(faces: FaceField) -> Tensor:
    patch = faces.grid.patches[_X_PLUS][0]
    return faces.boundary_side(BoundaryKind.DOMAIN, FaceSide.OWNER)[patch.idx]


def _constrained(
    grid: AxisProjectedGrid,
    condition: BoundaryCondition,
    outlet: list[float],
    rho: CellField | None = None,
    pressure_value: float = 2.0,
) -> CellField:
    pressure = _field(grid, pressure_value, dimKinematicPressure, condition)
    return constrain_pressure(
        pressure,
        _velocity(grid),
        _phi(grid, outlet),
        _r_at_u(grid),
        rho=rho,
    )


class TestNumerics:
    @pytest.mark.parametrize("rho", [None, 2.0])
    def test_fixed_flux_sets_gradient_from_predicted_flux(
        self, rho: float | None
    ) -> None:
        """``snGrad p = (phiHbyA - rho Sf.U) / (|Sf| rAU)`` on x+.

        ``|Sf| = 0.025``, ``rAU = 4`` and ``U = (1, 0, 0)``; the boundary
        value is ``p_P + gradient / deltaCoeff`` with
        ``1 / deltaCoeff = 0.125``.
        """
        grid = make_grid()
        density = (
            None
            if rho is None
            else correct_boundary(_field(grid, rho, dimless))
        )
        values = require_boundary(
            _constrained(grid, FixedFluxPressureBC(), _PREDICTED, density)
        )
        target = (1.0 if rho is None else rho) * 0.025
        predicted = torch.tensor(_PREDICTED, dtype=grid.dtype)
        gradient = (predicted - target) / (0.025 * 4.0)
        torch.testing.assert_close(_x_plus(values.gradient_boundary), gradient)
        torch.testing.assert_close(_x_plus(values.psi), 2.0 + 0.125 * gradient)
        assert _x_plus(values.gradient_internal).tolist() == [0.0] * 4

    def test_inlet_outlet_fixes_value_only_on_inflow_faces(self) -> None:
        grid = make_grid()
        condition = InletOutletBC(torch.tensor(7.0))
        values = require_boundary(_constrained(grid, condition, _PREDICTED))
        assert _x_plus(values.psi).tolist() == [2.0, 2.0, 2.0, 7.0]

    @pytest.mark.parametrize(("sign", "expected"), [(1.0, 10.0), (-1.0, 9.5)])
    def test_total_pressure_subtracts_dynamic_head_on_inflow(
        self, sign: float, expected: float
    ) -> None:
        grid = make_grid()
        condition = TotalPressureBC(torch.tensor(10.0))
        values = require_boundary(
            _constrained(grid, condition, [sign * 0.025] * 4)
        )
        assert _x_plus(values.psi).tolist() == pytest.approx([expected] * 4)

    def test_other_patches_keep_their_local_evaluation(self) -> None:
        grid = make_grid()
        pressure = _field(
            grid, 2.0, dimKinematicPressure, DirichletBC(torch.tensor(-3.0))
        )
        constrained = constrain_pressure(
            pressure, _velocity(grid), _phi(grid, _PREDICTED), _r_at_u(grid)
        )
        torch.testing.assert_close(
            require_boundary(constrained).psi.domain,
            require_boundary(correct_boundary(pressure)).psi.domain,
        )

    def test_calculated_pressure_is_returned_unchanged(self) -> None:
        grid = make_grid()
        pressure = correct_boundary(
            _field(grid, 2.0, dimKinematicPressure)
        ) * torch.tensor(1.0, dtype=grid.dtype)
        assert pressure.calculated
        constrained = constrain_pressure(
            pressure, _velocity(grid), _phi(grid, _PREDICTED), _r_at_u(grid)
        )
        assert constrained is pressure


class TestErrorHandling:
    def test_fixed_flux_on_vector_field_is_rejected(self) -> None:
        grid = make_grid()
        pressure = _field(
            grid, [0.0, 0.0, 0.0], dimKinematicPressure, FixedFluxPressureBC()
        )
        with pytest.raises(ValueError, match="requires a scalar field"):
            constrain_pressure(
                pressure,
                _velocity(grid),
                _phi(grid, _PREDICTED),
                _r_at_u(grid),
            )


def _fixed_flux(grid: AxisProjectedGrid) -> Tensor:
    field = _constrained(grid, FixedFluxPressureBC(), _PREDICTED)
    return require_boundary(field).gradient_boundary.domain


@pytest.mark.gpu
def test_constrain_pressure_matches_cuda() -> None:
    assert_matches_cuda(_fixed_flux, make_grid())
