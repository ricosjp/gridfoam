"""Reference-cell detection and the ``adjustPhi`` flux balance."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.algorithm.support.phi import adjust_phi, needs_reference
from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    NoSlipBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.flow import InletOutletBC, TotalPressureBC
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.utils.dimensions import (
    dimKinematicPressure,
    dimVelocity,
    dimVolumetricFlux,
)

_P = DomainBoundaryPatch


def _velocity(
    grid: AxisProjectedGrid,
    overrides: Mapping[PatchName, BoundaryCondition] | None = None,
) -> CellField:
    """Inlet x-, outlet x+, walls on y, empty z."""
    conditions: dict[PatchName, BoundaryCondition] = {
        _P.X_MINUS: DirichletBC(torch.tensor([1.0, 0.0, 0.0])),
        _P.X_PLUS: ZeroGradientBC(),
        _P.Y_MINUS: NoSlipBC(),
        _P.Y_PLUS: NoSlipBC(),
        _P.Z_MINUS: EmptyBC(),
        _P.Z_PLUS: EmptyBC(),
    }
    conditions.update(overrides or {})
    field = CellField.zeros(grid, dimVelocity, (3,))
    return field.with_boundary_conditions(conditions)


def _pressure(
    grid: AxisProjectedGrid, x_plus: BoundaryCondition | None = None
) -> CellField:
    conditions: dict[PatchName, BoundaryCondition] = {
        name: EmptyBC() if name in (_P.Z_MINUS, _P.Z_PLUS) else ZeroGradientBC()
        for name in grid.patches
    }
    if x_plus is not None:
        conditions[_P.X_PLUS] = x_plus
    return CellField.zeros(grid, dimKinematicPressure).with_boundary_conditions(
        conditions
    )


def _flux(
    grid: AxisProjectedGrid, inflow: list[float], outflow: list[float]
) -> FaceField:
    """Unit internal flux, ``inflow`` on x- and ``outflow`` on x+."""
    phi = FaceField.zeros(grid, dimVolumetricFlux)
    domain = phi.domain.clone()
    opts = {"dtype": grid.dtype, "device": grid.device}
    domain[grid.patches[_P.X_MINUS][0].idx] = torch.tensor(inflow, **opts)
    domain[grid.patches[_P.X_PLUS][0].idx] = torch.tensor(outflow, **opts)
    single = torch.linspace(0.1, 1.0, phi.single.numel(), **opts)
    return replace(phi, single=single, domain=domain)


def _x_plus(phi: FaceField) -> Tensor:
    return phi.domain[phi.grid.patches[_P.X_PLUS][0].idx]


_INFLOW = [-0.025] * 4


class TestNumerics:
    def test_field_without_boundary_needs_reference(self) -> None:
        assert needs_reference(CellField.zeros(make_grid(), dimVelocity))

    def test_only_gradient_patches_need_reference(self) -> None:
        assert needs_reference(_pressure(make_grid()))

    @pytest.mark.parametrize(
        "condition",
        [
            DirichletBC(torch.tensor(0.0)),
            TotalPressureBC(torch.tensor(0.0)),
        ],
    )
    def test_fixed_value_patch_needs_no_reference(
        self, condition: BoundaryCondition
    ) -> None:
        assert not needs_reference(_pressure(make_grid(), condition))

    def test_velocity_inlet_fixes_value_and_needs_no_reference(self) -> None:
        assert not needs_reference(_velocity(make_grid()))

    def test_outflow_is_scaled_to_match_inflow(self) -> None:
        grid = make_grid()
        phi = _flux(grid, _INFLOW, [0.0125] * 4)
        adjusted, closed = adjust_phi(phi, _velocity(grid), _pressure(grid))
        assert _x_plus(adjusted).tolist() == pytest.approx([0.025] * 4)
        torch.testing.assert_close(adjusted.single, phi.single)
        assert not closed

    def test_inflow_face_on_adjustable_patch_is_left_alone(self) -> None:
        """Only outflow faces scale: ``0.06 -> 0.11`` balances the inlet."""
        grid = make_grid()
        phi = _flux(grid, _INFLOW, [0.02, -0.01, 0.02, 0.02])
        adjusted, _ = adjust_phi(phi, _velocity(grid), _pressure(grid))
        factor = 0.11 / 0.06
        expected = [0.02 * factor, -0.01, 0.02 * factor, 0.02 * factor]
        assert _x_plus(adjusted).tolist() == pytest.approx(expected)
        boundary = adjusted.domain.sum()
        assert float(boundary) == pytest.approx(0.0, abs=1e-15)

    def test_only_remaining_outflow_is_assigned_to_adjustable_faces(
        self,
    ) -> None:
        grid = make_grid()
        phi = _flux(grid, [-0.04, -0.04, 0.01, 0.03], [0.05] * 4)
        adjusted, closed = adjust_phi(phi, _velocity(grid), _pressure(grid))
        assert _x_plus(adjusted).tolist() == pytest.approx([0.01] * 4)
        assert float(adjusted.domain.sum()) == pytest.approx(0.0, abs=1e-15)
        assert not closed

    def test_inlet_outlet_patch_is_adjustable(self) -> None:
        grid = make_grid()
        velocity = _velocity(grid, {_P.X_PLUS: InletOutletBC(torch.zeros(3))})
        phi = _flux(grid, _INFLOW, [0.05] * 4)
        adjusted, _ = adjust_phi(phi, velocity, _pressure(grid))
        assert _x_plus(adjusted).tolist() == pytest.approx([0.025] * 4)

    def test_fixed_pressure_returns_the_flux_unchanged(self) -> None:
        grid = make_grid()
        phi = _flux(grid, _INFLOW, [0.0125] * 4)
        pressure = _pressure(grid, DirichletBC(torch.tensor(0.0)))
        adjusted, closed = adjust_phi(phi, _velocity(grid), pressure)
        assert adjusted is phi
        assert not closed

    def test_zero_boundary_flux_reports_closed_domain(self) -> None:
        grid = make_grid()
        phi = _flux(grid, [0.0] * 4, [0.0] * 4)
        adjusted, closed = adjust_phi(phi, _velocity(grid), _pressure(grid))
        assert closed
        torch.testing.assert_close(adjusted.domain, phi.domain)

    def test_adjusted_outflow_tracks_inflow_gradient(self) -> None:
        grid = make_grid()
        phi = _flux(grid, _INFLOW, [0.0125] * 4)
        domain = phi.domain.clone().requires_grad_(True)
        adjusted, _ = adjust_phi(
            replace(phi, domain=domain), _velocity(grid), _pressure(grid)
        )
        (gradient,) = torch.autograd.grad(_x_plus(adjusted).sum(), domain)
        inlet = grid.patches[_P.X_MINUS][0].idx
        outlet = grid.patches[_P.X_PLUS][0].idx
        torch.testing.assert_close(
            gradient[inlet], torch.full((4,), -1.0, dtype=grid.dtype)
        )
        torch.testing.assert_close(
            gradient[outlet], torch.zeros(4, dtype=grid.dtype)
        )


class TestErrorHandling:
    def test_vector_flux_is_rejected(self) -> None:
        grid = make_grid()
        phi = FaceField.zeros(grid, dimVolumetricFlux, (3,))
        with pytest.raises(ValueError, match="scalar flux"):
            adjust_phi(phi, _velocity(grid), _pressure(grid))

    def test_velocity_without_boundary_is_rejected(self) -> None:
        grid = make_grid()
        phi = _flux(grid, _INFLOW, [0.0125] * 4)
        velocity = CellField.zeros(grid, dimVelocity, (3,))
        with pytest.raises(ValueError, match="velocity boundary conditions"):
            adjust_phi(phi, velocity, _pressure(grid))

    def test_imbalance_on_fixed_flux_patches_is_rejected(self) -> None:
        grid = make_grid()
        velocity = _velocity(
            grid, {_P.X_PLUS: DirichletBC(torch.tensor([0.4, 0.0, 0.0]))}
        )
        phi = _flux(grid, _INFLOW, [0.01] * 4)
        with pytest.raises(ValueError, match="continuity error"):
            adjust_phi(phi, velocity, _pressure(grid))


def _adjusted(grid: AxisProjectedGrid) -> Tensor:
    phi = _flux(grid, _INFLOW, [0.02, -0.01, 0.02, 0.02])
    adjusted, _ = adjust_phi(phi, _velocity(grid), _pressure(grid))
    return adjusted.domain


@pytest.mark.gpu
def test_adjust_phi_matches_cuda() -> None:
    assert_matches_cuda(_adjusted, make_grid())
