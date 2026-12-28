"""External wall heat flux and Marshak radiation conditions."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.fields import uniform_field, zero_gradient_conditions
from tests.helpers.grids import immersed_plane_grid, make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import DirichletBC, ZeroGradientBC
from gridfoam.boundary.conditions.heat import (
    ExternalWallHeatFluxTemperatureBC,
    MarshakRadiationBC,
)
from gridfoam.boundary.conditions.interfaces import BoundaryInputs
from gridfoam.boundary.correct import correct_boundary, correct_coupled_boundary
from gridfoam.core.fields import CellFieldTransfer, FaceField, require_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.enums import DomainBoundaryPatch, ExternalWallHeatFluxMode
from gridfoam.utils.constants import STEFAN_BOLTZMANN
from gridfoam.utils.dimensions import dimless

_POWER = ExternalWallHeatFluxMode.POWER
_FLUX = ExternalWallHeatFluxMode.FLUX
_COEFFICIENT = ExternalWallHeatFluxMode.COEFFICIENT
_NU = 0.01
_PR = 0.5
_KAPPA = _NU / _PR
_DELTA = 1.0 / 0.125


def _patch(grid: AxisProjectedGrid) -> PatchFaces:
    return grid.patches[DomainBoundaryPatch.X_PLUS][0]


def _evaluate(
    condition: ExternalWallHeatFluxTemperatureBC,
    *,
    temperature: float = 300.0,
    **extra: object,
) -> tuple[Tensor, Tensor, Tensor]:
    grid = make_grid()
    return condition.evaluate(
        uniform_field(grid, temperature),
        _patch(grid),
        nu=uniform_field(grid, _NU),
        pr=_PR,
        **extra,  # type: ignore[arg-type]
    )


class TestErrorHandling:
    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"mode": _POWER}, "power mode requires Q"),
            ({"mode": _FLUX}, "flux mode requires q"),
            ({"mode": _COEFFICIENT, "h": 1.0}, "requires h and Ta"),
            ({"mode": _COEFFICIENT, "Ta": 1.0}, "requires h and Ta"),
            (
                {"mode": _FLUX, "q": 1.0, "thickness_layers": (0.1,)},
                "same length",
            ),
        ],
    )
    def test_missing_or_inconsistent_mode_parameters_raise(
        self, kwargs: dict[str, object], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            ExternalWallHeatFluxTemperatureBC(**kwargs)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("which", "message"),
        [("field", "scalar field"), ("nu", "molecular viscosity")],
    )
    def test_heat_flux_rejects_vector_input(
        self, which: str, message: str
    ) -> None:
        grid = make_grid()
        condition = ExternalWallHeatFluxTemperatureBC(mode=_FLUX, q=1.0)
        vector = uniform_field(grid, [1.0, 0.0, 0.0])
        with pytest.raises(ValueError, match=message):
            condition.evaluate(
                vector if which == "field" else uniform_field(grid, 300.0),
                _patch(grid),
                nu=vector if which == "nu" else uniform_field(grid, _NU),
                pr=_PR,
            )

    @pytest.mark.parametrize("pr", [0.0, -1.0])
    def test_heat_flux_rejects_nonpositive_prandtl(self, pr: float) -> None:
        grid = make_grid()
        condition = ExternalWallHeatFluxTemperatureBC(mode=_FLUX, q=1.0)
        with pytest.raises(ValueError, match="positive Pr"):
            condition.evaluate(
                uniform_field(grid, 300.0),
                _patch(grid),
                nu=uniform_field(grid, _NU),
                pr=pr,
            )

    @pytest.mark.parametrize(
        ("which", "message"),
        [
            ("field", "scalar field"),
            ("T", "temperature T"),
            ("gamma_rad", "gammaRad"),
        ],
    )
    def test_marshak_rejects_vector_input(
        self, which: str, message: str
    ) -> None:
        grid = make_grid()
        fields = {
            name: uniform_field(grid, [1.0, 1.0, 1.0] if name == which else 1.0)
            for name in ("field", "T", "gamma_rad")
        }
        with pytest.raises(ValueError, match=message):
            MarshakRadiationBC().evaluate(
                fields["field"],
                _patch(grid),
                temperature=fields["T"],
                gamma_rad=fields["gamma_rad"],
            )


class TestNumerics:
    @pytest.mark.parametrize("rho_cp", [1.0, 2.0])
    def test_flux_mode_imposes_gradient_q_over_kappa(
        self, rho_cp: float
    ) -> None:
        condition = ExternalWallHeatFluxTemperatureBC(mode=_FLUX, q=4.0)
        fraction, ref_v, ref_g = _evaluate(condition, rho_cp_ref=rho_cp)
        assert not bool(fraction.any())
        torch.testing.assert_close(ref_v, torch.full_like(ref_v, 300.0))
        expected = 4.0 / rho_cp / _KAPPA
        torch.testing.assert_close(ref_g, torch.full_like(ref_g, expected))

    def test_power_mode_spreads_over_patch_area(self) -> None:
        condition = ExternalWallHeatFluxTemperatureBC(mode=_POWER, Q=0.5)
        _, _, ref_g = _evaluate(condition)
        area = 4 * 0.025
        expected = 0.5 / area / _KAPPA
        torch.testing.assert_close(ref_g, torch.full_like(ref_g, expected))

    def test_heat_flux_alphat_adds_to_kappa(self) -> None:
        grid = make_grid()
        condition = ExternalWallHeatFluxTemperatureBC(mode=_FLUX, q=1.0)
        _, _, ref_g = _evaluate(condition, alphat=uniform_field(grid, 0.03))
        expected = 1.0 / (_KAPPA + 0.03)
        torch.testing.assert_close(ref_g, torch.full_like(ref_g, expected))

    def test_heat_flux_nut_over_prt_adds_to_kappa(self) -> None:
        grid = make_grid()
        condition = ExternalWallHeatFluxTemperatureBC(mode=_FLUX, q=1.0)
        _, _, ref_g = _evaluate(
            condition, nut=uniform_field(grid, 0.06), prt=2.0
        )
        expected = 1.0 / (_KAPPA + 0.03)
        torch.testing.assert_close(ref_g, torch.full_like(ref_g, expected))

    def test_radiative_heat_tracks_previous_updates_and_detaches(self) -> None:
        grid = make_grid()
        patch = _patch(grid)
        bc = ExternalWallHeatFluxTemperatureBC(
            mode=_FLUX, q=0.0, qr_relaxation=0.5
        )
        initial = uniform_field(grid, 300.0).with_boundary_conditions(
            zero_gradient_conditions(grid, {patch.name: bc})
        )
        raw = grid.cell_volumes.new_tensor(100.0, requires_grad=True)
        inputs = BoundaryInputs(
            nu=uniform_field(grid, 1.0),
            pr=1.0,
            qr=uniform_field(grid, 0.0).with_data(raw.expand(grid.num_cells)),
        )
        current = initial
        for expected in (50.0, 75.0, 87.5):
            current = correct_coupled_boundary(
                current.with_data(current.data), inputs
            )
            flux = require_boundary(current).gradient_boundary.on_patch(patch)
            torch.testing.assert_close(flux, torch.full_like(flux, expected))
        assert torch.autograd.grad(flux.mean(), raw)[0].item() == pytest.approx(
            0.875
        )
        cold = replace(inputs, qr=uniform_field(grid, 0.0))
        for start, expected in [(initial, 0.0), (current.detach(), 43.75)]:
            updated = correct_coupled_boundary(start, cold)
            flux = require_boundary(updated).gradient_boundary.on_patch(patch)
            assert not flux.requires_grad
            torch.testing.assert_close(flux, torch.full_like(flux, expected))

    def test_remeshing_starts_fresh_wall_history(self) -> None:
        grid = make_grid()
        bc = ExternalWallHeatFluxTemperatureBC(
            mode=_FLUX, q=0.0, qr_relaxation=0.5
        )
        initial = uniform_field(grid, 300.0).with_boundary_conditions(
            zero_gradient_conditions(grid, {_patch(grid).name: bc})
        )
        current = correct_coupled_boundary(
            initial,
            BoundaryInputs(
                nu=uniform_field(grid, 1.0),
                pr=1.0,
                qr=uniform_field(grid, 100.0),
            ),
        )
        target = make_grid((6, 6, 1))
        mapped = CellFieldTransfer(grid, target).map(current)

        fresh = correct_coupled_boundary(
            mapped,
            BoundaryInputs(
                nu=uniform_field(target, 1.0),
                pr=1.0,
                qr=uniform_field(target, 100.0),
            ),
        )
        flux = require_boundary(fresh).gradient_boundary.on_patch(
            _patch(target)
        )
        torch.testing.assert_close(flux, torch.full_like(flux, 50.0))

    def test_zero_mixed_relaxation_holds_the_initial_temperature(self) -> None:
        condition = ExternalWallHeatFluxTemperatureBC(
            mode=_COEFFICIENT, h=1.0, Ta=280.0, relaxation=0.0
        )
        fraction, ref_v, _ = _evaluate(condition, temperature=310.0)
        torch.testing.assert_close(fraction, torch.ones_like(fraction))
        torch.testing.assert_close(ref_v, torch.full_like(ref_v, 310.0))

    @pytest.mark.parametrize("h", [1.0, 25.0])
    def test_coefficient_mode_mixes_towards_ambient(self, h: float) -> None:
        condition = ExternalWallHeatFluxTemperatureBC(
            mode=_COEFFICIENT, h=h, Ta=280.0
        )
        fraction, ref_v, ref_g = _evaluate(condition)
        expected = h / (h + _KAPPA * _DELTA)
        torch.testing.assert_close(
            fraction, torch.full_like(fraction, expected)
        )
        torch.testing.assert_close(ref_v, torch.full_like(ref_v, 280.0))
        assert not bool(ref_g.any())

    def test_heat_flux_layers_add_series_resistance(self) -> None:
        condition = ExternalWallHeatFluxTemperatureBC(
            mode=_COEFFICIENT,
            h=10.0,
            Ta=280.0,
            thickness_layers=(0.1, 0.3),
            kappa_layers=(0.5, 1.5),
        )
        fraction, _, _ = _evaluate(condition)
        hp = 1.0 / (1.0 / 10.0 + 0.4)
        expected = hp / (hp + _KAPPA * _DELTA)
        torch.testing.assert_close(
            fraction, torch.full_like(fraction, expected)
        )

    def test_heat_flux_emissivity_adds_linearized_radiation(self) -> None:
        """Radiation adds ``eps sigma (Ta^3 + T^3 + Ta T (Ta + T))`` to h."""
        condition = ExternalWallHeatFluxTemperatureBC(
            mode=_COEFFICIENT, h=1.0, Ta=280.0, emissivity=0.9
        )
        fraction, _, _ = _evaluate(condition)
        t, ta = 300.0, 280.0
        hp = 1.0 + 0.9 * STEFAN_BOLTZMANN * (ta**3 + t**3 + ta * t * (ta + t))
        expected = hp / (hp + _KAPPA * _DELTA)
        torch.testing.assert_close(
            fraction, torch.full_like(fraction, expected)
        )

    @pytest.mark.parametrize(
        ("condition", "heat_flux"),
        [
            (ExternalWallHeatFluxTemperatureBC(mode=_FLUX, q=4.0), 4.0),
            # The side has area 0.1 m².
            (ExternalWallHeatFluxTemperatureBC(mode=_POWER, Q=-0.4), -4.0),
            (ExternalWallHeatFluxTemperatureBC(mode=_FLUX, q=0.0), 0.0),
            (ExternalWallHeatFluxTemperatureBC(mode=_POWER, Q=0.0), 0.0),
        ],
    )
    def test_relaxed_wall_preserves_equilibrium_and_approaches_imposed_flux(
        self, condition: ExternalWallHeatFluxTemperatureBC, heat_flux: float
    ) -> None:
        """Relax toward the imposed flux without reversing or overshooting."""
        grid = make_grid()
        patch = _patch(grid)
        bc = replace(condition, relaxation=0.5)
        field = uniform_field(grid, 280.0).with_boundary_conditions(
            zero_gradient_conditions(grid, {patch.name: bc})
        )
        inputs = BoundaryInputs(nu=uniform_field(grid, 1.0), pr=1.0)
        for correction in range(24):
            field = correct_coupled_boundary(field, inputs)
            wall = require_boundary(field).psi.on_patch(patch)
            flux = (wall - field.data[patch.adj_cells]) / patch.mag_d
            if correction == 0:
                # The initial wall and cell temperatures coincide.
                initial = torch.full_like(flux, bc.relaxation * heat_flux)
                torch.testing.assert_close(flux, initial)
            assert torch.all(flux * heat_flux >= 0.0)
            assert torch.all(flux.abs() <= abs(heat_flux) + 1e-10)
        torch.testing.assert_close(
            flux, torch.full_like(flux, heat_flux), rtol=1e-6, atol=1e-10
        )

    def test_relaxed_coefficient_wall_balances_radiation_and_convection(
        self,
    ) -> None:
        grid = make_grid()
        patch = _patch(grid)
        bc = ExternalWallHeatFluxTemperatureBC(
            mode=_COEFFICIENT,
            h=8.0,
            Ta=280.0,
            relaxation=0.5,
            qr_relaxation=0.5,
        )
        field = uniform_field(grid, 300.0).with_boundary_conditions(
            zero_gradient_conditions(grid, {patch.name: bc})
        )
        inputs = BoundaryInputs(
            nu=uniform_field(grid, 1.0),
            pr=1.0,
            qr=FaceField.filled(grid, dimless, 4.0),
        )
        field = correct_coupled_boundary(field, inputs)
        # Half the radiation has arrived. Equal film and cell conductances
        # give a target fraction of 1/2, relaxed from 1 to 3/4.
        first = require_boundary(field).psi.on_patch(patch)
        reference = 0.5 * (300.0 + 280.0 + 2.0 / 8.0)
        expected = 0.75 * reference + 0.25 * 300.0
        torch.testing.assert_close(first, torch.full_like(first, expected))
        for _ in range(29):
            field = correct_coupled_boundary(
                field.with_data(field.data), inputs
            )
        wall = require_boundary(field).psi.on_patch(patch)
        conduction = (wall - 300.0) / patch.mag_d
        torch.testing.assert_close(conduction, 8.0 * (280.0 - wall) + 4.0)

    @pytest.mark.parametrize("emissivity", [1.0, 0.5, 0.0])
    def test_marshak_mixes_cell_towards_blackbody_radiation(
        self, emissivity: float
    ) -> None:
        grid = make_grid()
        field = uniform_field(grid, 0.0)
        fraction, ref_v, ref_g = MarshakRadiationBC(emissivity).evaluate(
            field,
            _patch(grid),
            temperature=uniform_field(grid, 400.0),
            gamma_rad=uniform_field(grid, 0.02),
        )
        ep = emissivity / (2.0 * (2.0 - emissivity))
        expected = ep / (ep + 0.02 * _DELTA)
        torch.testing.assert_close(
            fraction, torch.full_like(fraction, expected), atol=0, rtol=1e-12
        )
        radiation = 4.0 * STEFAN_BOLTZMANN * 400.0**4
        torch.testing.assert_close(ref_v, torch.full_like(ref_v, radiation))
        assert not bool(ref_g.any())

    def test_marshak_emits_at_the_wall_temperature(self) -> None:
        """A fixed-temperature wall radiates at ``T_w``, not at the cell."""
        grid = make_grid()
        patch = _patch(grid)
        temperature = correct_boundary(
            uniform_field(grid, 400.0).with_boundary_conditions(
                {
                    name: (
                        DirichletBC(torch.tensor(500.0, dtype=torch.float64))
                        if name == DomainBoundaryPatch.X_PLUS
                        else ZeroGradientBC()
                    )
                    for name in grid.patches
                }
            )
        )
        _, ref_v, _ = MarshakRadiationBC().evaluate(
            uniform_field(grid, 0.0),
            patch,
            temperature=temperature,
            gamma_rad=uniform_field(grid, 0.02),
        )
        radiation = 4.0 * STEFAN_BOLTZMANN * 500.0**4
        torch.testing.assert_close(ref_v, torch.full_like(ref_v, radiation))

    def test_marshak_custom_sigma_scales_reference_value(self) -> None:
        grid = make_grid()
        _, ref_v, _ = MarshakRadiationBC().evaluate(
            uniform_field(grid, 0.0),
            _patch(grid),
            temperature=uniform_field(grid, 2.0),
            gamma_rad=uniform_field(grid, 1.0),
            sigma=1.0,
        )
        torch.testing.assert_close(ref_v, torch.full_like(ref_v, 64.0))


def _coefficient(grid: AxisProjectedGrid) -> tuple[Tensor, ...]:
    condition = ExternalWallHeatFluxTemperatureBC(
        mode=_COEFFICIENT, h=5.0, Ta=280.0, emissivity=0.8
    )
    return condition.evaluate(
        CellField(grid, 290.0 + grid.cell_centers[:, 0], dimless),
        _patch(grid),
        nu=uniform_field(grid, _NU),
        pr=_PR,
    )


@pytest.mark.gpu
def test_coefficient_mode_matches_cuda() -> None:
    assert_matches_cuda(_coefficient, make_grid())


def _tilted(tmp_path: Path) -> tuple[AxisProjectedGrid, PatchFaces]:
    """Immersed x-face side whose wall normal is turned 60 degrees.

    The face axis is x, so ``|n . e_x| = 1/2`` and the wall-normal
    distance is half the axial one.
    """
    grid = immersed_plane_grid(tmp_path, 8, 0.3)
    patch = grid.patches["_default"][0]
    normal = torch.tensor([0.5, math.sqrt(3.0) / 2.0, 0.0], dtype=grid.dtype)
    tilted = replace(patch, wall_normal=normal.expand(patch.num_faces, 3))
    return grid, tilted


class TestCutFaces:
    """A wall-normal flux on a cut face is projected on the face axis."""

    def test_flux_mode_scales_gradient_by_axis_cosine(
        self, tmp_path: Path
    ) -> None:
        grid, patch = _tilted(tmp_path)
        condition = ExternalWallHeatFluxTemperatureBC(mode=_FLUX, q=4.0)
        _, _, ref_g = condition.evaluate(
            uniform_field(grid, 300.0),
            patch,
            nu=uniform_field(grid, _NU),
            pr=_PR,
        )
        expected = 0.5 * 4.0 / _KAPPA
        torch.testing.assert_close(ref_g, torch.full_like(ref_g, expected))

    def test_radiation_history_is_independent_on_each_side(
        self, tmp_path: Path
    ) -> None:
        grid = immersed_plane_grid(tmp_path, 8, 0.3)
        bc = ExternalWallHeatFluxTemperatureBC(
            mode=_POWER, Q=10.0, qr_relaxation=0.5
        )
        field = uniform_field(grid, 300.0).with_boundary_conditions(
            zero_gradient_conditions(grid, {"_default": bc})
        )
        sides = grid.patches["_default"]
        qr = FaceField.zeros(grid, dimless)
        for side, raw in zip(sides, (100.0, -20.0), strict=True):
            qr = qr.scatter_boundary_side(
                side.kind,
                side.side,
                side.idx,
                torch.full_like(side.mag_Sf, raw),
            )
        inputs = BoundaryInputs(nu=uniform_field(grid, 1.0), pr=1.0, qr=qr)
        for weight in (0.5, 0.75):
            field = correct_coupled_boundary(field, inputs)
            for side in sides:
                gradient = require_boundary(field).gradient_boundary.on_patch(
                    side
                )
                power = (
                    (gradient - weight * qr.on_patch(side)) * side.mag_Sf
                ).sum()
                assert power.item() == pytest.approx(10.0)

    def test_power_mode_conserves_total_power(self, tmp_path: Path) -> None:
        grid, patch = _tilted(tmp_path)
        condition = ExternalWallHeatFluxTemperatureBC(mode=_POWER, Q=0.5)
        _, _, ref_g = condition.evaluate(
            uniform_field(grid, 300.0),
            patch,
            nu=uniform_field(grid, _NU),
            pr=_PR,
        )
        total = (_KAPPA * ref_g * patch.mag_Sf).sum()
        torch.testing.assert_close(total, total.new_tensor(0.5))

    def test_coefficient_mode_uses_wall_normal_distance(
        self, tmp_path: Path
    ) -> None:
        grid, patch = _tilted(tmp_path)
        condition = ExternalWallHeatFluxTemperatureBC(
            mode=_COEFFICIENT, h=1.0, Ta=280.0
        )
        fraction, _, _ = condition.evaluate(
            uniform_field(grid, 300.0),
            patch,
            nu=uniform_field(grid, _NU),
            pr=_PR,
        )
        distance = 0.5 * patch.mag_d
        expected = 1.0 / (1.0 + _KAPPA / distance)
        torch.testing.assert_close(fraction, expected)

    def test_marshak_uses_wall_normal_distance(self, tmp_path: Path) -> None:
        grid, patch = _tilted(tmp_path)
        fraction, _, _ = MarshakRadiationBC(emissivity=1.0).evaluate(
            uniform_field(grid, 0.0),
            patch,
            temperature=uniform_field(grid, 300.0),
            gamma_rad=uniform_field(grid, 0.2),
        )
        expected = 1.0 / (1.0 + 0.2 / (0.5 * patch.mag_d) / 0.5)
        torch.testing.assert_close(fraction, expected)
