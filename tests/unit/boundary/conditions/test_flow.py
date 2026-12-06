"""Flux-dependent velocity and pressure boundary conditions."""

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
    FixedFluxPressureBC,
    InletOutletBC,
    PressureInletOutletVelocityBC,
    TotalPressureBC,
)
from gridfoam.boundary.conditions.helpers import blend_boundary
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.utils.dimensions import (
    PhlowerDimensionTensor,
    dimCompressibility,
    dimDensity,
    dimKinematicPressure,
    dimless,
    dimPressure,
    dimTime,
    dimVelocity,
    dimVolumetricFlux,
)

_X_PLUS = DomainBoundaryPatch.X_PLUS
_EMPTY = (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS)


def _field(
    grid: AxisProjectedGrid,
    data: Tensor,
    dimension: PhlowerDimensionTensor = dimless,
    overrides: Mapping[PatchName, BoundaryCondition] | None = None,
) -> CellField:
    """Field with zero gradient walls, empty z patches and ``overrides``."""
    conditions: dict[PatchName, BoundaryCondition] = {
        name: EmptyBC() if name in _EMPTY else ZeroGradientBC()
        for name in grid.patches
    }
    conditions.update(overrides or {})
    return CellField(grid, data, dimension).with_boundary_conditions(conditions)


def _uniform(grid: AxisProjectedGrid, value: list[float] | float) -> Tensor:
    tensor = torch.tensor(value, dtype=grid.dtype, device=grid.device)
    return tensor.expand(grid.num_cells, *tensor.shape).clone()


def _patch(grid: AxisProjectedGrid) -> PatchFaces:
    return grid.patches[_X_PLUS][0]


def _phi(grid: AxisProjectedGrid, outlet: list[float]) -> FaceField:
    """Zero flux except ``outlet`` on the x+ faces."""
    phi = FaceField.zeros(grid, dimVolumetricFlux)
    patch = _patch(grid)
    domain = phi.domain.clone()
    domain[patch.idx] = torch.tensor(
        outlet, dtype=grid.dtype, device=grid.device
    )
    return phi.with_boundary_side(patch.kind, patch.side, domain)


def _velocity(grid: AxisProjectedGrid, value: list[float]) -> CellField:
    """Corrected velocity whose x+ face value is ``value``."""
    conditions: dict[PatchName, BoundaryCondition] = {
        _X_PLUS: DirichletBC(torch.tensor(value))
    }
    field = _field(grid, _uniform(grid, value), dimVelocity, conditions)
    return correct_boundary(field)


_SIGNS = [-1.0, 2.0, -0.5, 0.0]
_INFLOW = [True, False, True, False]


def _evaluate_total_pressure(
    dimension: PhlowerDimensionTensor,
    **fields: CellField,
) -> Tensor:
    grid = make_grid()
    pressure = _field(grid, _uniform(grid, 0.0), dimension)
    _, ref_v, _ = TotalPressureBC(torch.tensor(10.0)).evaluate(
        pressure,
        _patch(grid),
        velocity=_velocity(grid, [2.0, 0.0, 0.0]),
        phi=_phi(grid, _SIGNS),
        **fields,  # type: ignore[arg-type]
    )
    return ref_v


class TestErrorHandling:
    def test_inlet_outlet_value_shape_mismatch_raises(self) -> None:
        grid = make_grid()
        field = _field(grid, _uniform(grid, 0.0))
        with pytest.raises(ValueError, match="inlet value"):
            InletOutletBC(torch.ones(3)).evaluate(
                field, _patch(grid), phi=_phi(grid, _SIGNS)
            )

    def test_pressure_inlet_outlet_rejects_scalar_field(self) -> None:
        grid = make_grid()
        field = _field(grid, _uniform(grid, 0.0))
        with pytest.raises(ValueError, match="vector field"):
            PressureInletOutletVelocityBC().evaluate(
                field, _patch(grid), phi=_phi(grid, _SIGNS)
            )

    @pytest.mark.parametrize("gamma", [0.0, -1.0])
    def test_total_pressure_rejects_nonpositive_gamma(
        self, gamma: float
    ) -> None:
        with pytest.raises(ValueError, match="gamma"):
            TotalPressureBC(torch.tensor(1.0), gamma=gamma)

    @pytest.mark.parametrize(
        ("dimension", "message"),
        [(dimPressure, "needs rho or psi"), (dimless, "pressure dimensions")],
    )
    def test_total_pressure_rejects_unsupported_dimension(
        self, dimension: PhlowerDimensionTensor, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            _evaluate_total_pressure(dimension)

    def test_total_pressure_rejects_uncorrected_velocity(self) -> None:
        grid = make_grid()
        pressure = _field(grid, _uniform(grid, 0.0), dimKinematicPressure)
        velocity = _field(grid, _uniform(grid, [1.0, 0.0, 0.0]), dimVelocity)
        with pytest.raises(ValueError, match="evaluated"):
            TotalPressureBC(torch.tensor(1.0)).evaluate(
                pressure,
                _patch(grid),
                velocity=velocity,
                phi=_phi(grid, _SIGNS),
            )

    def test_fixed_flux_pressure_rejects_vector_field(self) -> None:
        grid = make_grid()
        field = _field(grid, _uniform(grid, [0.0, 0.0, 0.0]))
        velocity = _velocity(grid, [1.0, 0.0, 0.0])
        with pytest.raises(ValueError, match="scalar field"):
            FixedFluxPressureBC().evaluate(
                field,
                _patch(grid),
                phi_hby_a=_phi(grid, _SIGNS),
                r_at_u=velocity,
                velocity=velocity,
            )


class TestNumerics:
    def test_inlet_outlet_inflow_faces_take_inlet_value(self) -> None:
        grid = make_grid()
        data = grid.cell_centers[:, 1].clone()
        field = _field(grid, data)
        patch = _patch(grid)
        fraction, ref_v, ref_g = InletOutletBC(torch.tensor(5.0)).evaluate(
            field, patch, phi=_phi(grid, _SIGNS)
        )
        assert fraction.tolist() == [float(flag) for flag in _INFLOW]
        face = blend_boundary(field, patch, fraction, ref_v, ref_g)
        owner = data[patch.adj_cells]
        expected = torch.where(torch.tensor(_INFLOW), 5.0, owner)
        torch.testing.assert_close(face, expected)

    def test_inlet_outlet_vector_inlet_value_only_on_inflow_faces(self) -> None:
        grid = make_grid()
        field = _field(grid, _uniform(grid, [1.0, 2.0, 3.0]))
        inlet = torch.tensor([-1.0, 0.0, 0.0])
        _, ref_v, _ = InletOutletBC(inlet).evaluate(
            field, _patch(grid), phi=_phi(grid, _SIGNS)
        )
        assert ref_v[0].tolist() == [-1.0, 0.0, 0.0]
        assert ref_v[1].tolist() == [0.0, 0.0, 0.0]

    def test_pressure_inlet_outlet_outflow_copies_cell_velocity(self) -> None:
        grid = make_grid()
        field = _field(grid, _uniform(grid, [1.0, 2.0, 3.0]))
        patch = _patch(grid)
        fraction, ref_v, ref_g = PressureInletOutletVelocityBC().evaluate(
            field, patch, phi=_phi(grid, [1.0] * 4)
        )
        assert not bool(fraction.any())
        face = blend_boundary(field, patch, fraction, ref_v, ref_g)
        torch.testing.assert_close(face, field.data[patch.adj_cells])

    @pytest.mark.parametrize(
        ("tangential", "expected"),
        [
            (None, [1.0, 0.0, 0.0]),
            ([9.0, 2.0, 0.0], [1.0, 2.0, 0.0]),
        ],
    )
    def test_pressure_inlet_outlet_inflow_keeps_normal_and_reference_tangent(
        self, tangential: list[float] | None, expected: list[float]
    ) -> None:
        grid = make_grid()
        field = _field(grid, _uniform(grid, [1.0, 2.0, 3.0]))
        patch = _patch(grid)
        supplied = None if tangential is None else torch.tensor(tangential)
        fraction, ref_v, ref_g = PressureInletOutletVelocityBC(
            supplied
        ).evaluate(field, patch, phi=_phi(grid, [-1.0] * 4))
        torch.testing.assert_close(
            fraction[0], torch.tensor([0.0, 1.0, 1.0], dtype=grid.dtype)
        )
        face = blend_boundary(field, patch, fraction, ref_v, ref_g)
        torch.testing.assert_close(
            face, torch.tensor(expected, dtype=grid.dtype).expand(4, 3)
        )

    def test_total_pressure_kinematic_subtracts_inflow_head(self) -> None:
        ref_v = _evaluate_total_pressure(dimKinematicPressure)
        assert ref_v.tolist() == [8.0, 10.0, 8.0, 10.0]

    def test_total_pressure_static_uses_density(self) -> None:
        grid = make_grid()
        rho = correct_boundary(_field(grid, _uniform(grid, 3.0), dimDensity))
        ref_v = _evaluate_total_pressure(dimPressure, rho=rho)
        assert ref_v.tolist() == [4.0, 10.0, 4.0, 10.0]

    def test_total_pressure_compressible_uses_psi(self) -> None:
        grid = make_grid()
        psi = correct_boundary(
            _field(grid, _uniform(grid, 0.5), dimCompressibility)
        )
        ref_v = _evaluate_total_pressure(dimPressure, psi=psi)
        expected = [10.0 / 2.0, 10.0, 10.0 / 2.0, 10.0]
        torch.testing.assert_close(
            ref_v, torch.tensor(expected, dtype=torch.float64)
        )

    @pytest.mark.parametrize("rho", [None, 2.0])
    def test_fixed_flux_pressure_gradient_matches_predicted_flux(
        self, rho: float | None
    ) -> None:
        grid = make_grid()
        patch = _patch(grid)
        pressure = _field(grid, _uniform(grid, 0.0), dimKinematicPressure)
        r_at_u = correct_boundary(_field(grid, _uniform(grid, 4.0), dimTime))
        density = (
            None
            if rho is None
            else correct_boundary(_field(grid, _uniform(grid, rho)))
        )
        phi_hby_a = _phi(grid, [0.1, 0.0, 0.05, -0.05])
        fraction, ref_v, ref_g = FixedFluxPressureBC().evaluate(
            pressure,
            patch,
            phi_hby_a=phi_hby_a,
            r_at_u=r_at_u,
            velocity=_velocity(grid, [1.0, 0.0, 0.0]),
            rho=density,
        )
        assert not bool(fraction.any()) and not bool(ref_v.any())
        target = (1.0 if rho is None else rho) * 0.025
        predicted = torch.tensor([0.1, 0.0, 0.05, -0.05], dtype=grid.dtype)
        torch.testing.assert_close(ref_g, (predicted - target) / (0.025 * 4.0))


def _inflow_velocity(grid: AxisProjectedGrid) -> Tensor:
    field = _field(grid, grid.cell_centers.clone())
    patch = _patch(grid)
    fraction, ref_v, ref_g = PressureInletOutletVelocityBC(
        torch.tensor([0.0, 1.0, 0.0])
    ).evaluate(field, patch, phi=_phi(grid, _SIGNS))
    return blend_boundary(field, patch, fraction, ref_v, ref_g)


@pytest.mark.gpu
def test_pressure_inlet_outlet_matches_cuda() -> None:
    assert_matches_cuda(_inflow_velocity, make_grid())
