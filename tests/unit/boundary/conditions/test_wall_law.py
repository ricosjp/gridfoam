"""Viscous sublayer edge, near-wall layer integrals and the wall nut."""

from __future__ import annotations

import math

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from torch import Tensor

from gridfoam.boundary.conditions.wall_law import (
    jayatilleke_p,
    layer_alphat,
    layer_integrals,
    layer_nut,
    mean_t_plus,
    mean_u_plus,
    sublayer_thickness,
    y_plus_lam,
    y_plus_laminar,
    y_plus_thermal,
)

_F64 = torch.float64


class TestSublayerEdge:
    @pytest.mark.parametrize(("kappa", "e"), [(0.41, 9.8), (0.4, 9.0)])
    def test_y_plus_lam_is_log_law_fixed_point(
        self, kappa: float, e: float
    ) -> None:
        value = y_plus_lam(kappa=kappa, E=e)
        assert value == pytest.approx(math.log(e * value) / kappa, rel=1e-3)

    def test_default_constants(self) -> None:
        assert y_plus_lam(kappa=0.41, E=9.8) == pytest.approx(11.53, abs=0.01)

    def test_restart_keeps_threshold_above_intersection(self) -> None:
        value = y_plus_lam(kappa=0.2, E=9.8)
        assert value > 12.0
        assert value == pytest.approx(math.log(9.8 * value) / 0.2, rel=1e-3)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_tensor_edge_follows_like(self, dtype: torch.dtype) -> None:
        like = torch.zeros(3, dtype=dtype)
        value = y_plus_laminar(kappa=0.41, E=9.8, like=like)
        assert value.dtype == dtype
        assert value.shape == ()
        assert float(value) == pytest.approx(
            y_plus_lam(kappa=0.41, E=9.8), rel=1e-4
        )


class TestSublayerThickness:
    def test_thickness_scales_inversely_with_velocity(self) -> None:
        nu = torch.tensor([1e-5, 1e-5, 2e-5], dtype=_F64)
        u_k = torch.tensor([0.1, 0.2, 0.1], dtype=_F64)
        y_v = sublayer_thickness(nu, u_k, kappa=0.41, E=9.8)
        y_lam = float(y_plus_laminar(kappa=0.41, E=9.8, like=nu))
        torch.testing.assert_close(y_v, nu * y_lam / u_k)
        assert y_v[0] == pytest.approx(2.0 * y_v[1])

    def test_zero_velocity_is_infinite(self) -> None:
        nu = torch.tensor([1e-5, 1e-5], dtype=_F64)
        u_k = torch.tensor([0.0, 0.1], dtype=_F64)
        y_v = sublayer_thickness(nu, u_k, kappa=0.41, E=9.8)
        assert math.isinf(float(y_v[0]))
        assert math.isfinite(float(y_v[1]))


class TestLayerIntegrals:
    @pytest.mark.parametrize(
        ("y1", "y2", "y_v", "log_weight", "sublayer"),
        [
            (0.2, 0.8, 0.1, math.log(4.0), 0.0),
            (0.0, 0.5, 1.0, 0.0, 0.5),
            (0.1, 0.9, 0.3, math.log(3.0), 0.2),
            (0.0, 0.4, 0.1, math.log(4.0), 0.1),
            (0.3, 0.3, 0.1, 0.0, 0.0),
            (0.0, 0.5, math.inf, 0.0, 0.5),
        ],
    )
    def test_interval_split(
        self,
        y1: float,
        y2: float,
        y_v: float,
        log_weight: float,
        sublayer: float,
    ) -> None:
        log_part, inside = layer_integrals(
            torch.tensor([y1], dtype=_F64),
            torch.tensor([y2], dtype=_F64),
            torch.tensor([y_v], dtype=_F64),
        )
        assert float(log_part) == pytest.approx(log_weight)
        assert float(inside) == pytest.approx(sublayer)

    def test_log_weight_integrates_reciprocal(self) -> None:
        y1 = torch.tensor([0.05], dtype=_F64)
        y2 = torch.tensor([0.6], dtype=_F64)
        y_v = torch.tensor([0.2], dtype=_F64)
        log_part, _ = layer_integrals(y1, y2, y_v)
        samples = torch.linspace(0.2, 0.6, 20001, dtype=_F64)
        numeric = torch.trapezoid(1.0 / samples, samples)
        torch.testing.assert_close(log_part[0], numeric, rtol=1e-7, atol=0.0)


_KAPPA = 0.41
_E = 9.8


def _law(y_plus: Tensor) -> Tensor:
    y_v = y_plus_laminar(kappa=_KAPPA, E=_E, like=y_plus)
    logged = torch.log(_E * torch.clamp(y_plus, min=1e-12)) / _KAPPA
    return torch.where(y_plus > y_v, logged, y_plus)


class TestMeanUPlus:
    @pytest.mark.parametrize(
        ("lower", "upper"), [(0.0, 5.0), (0.0, 80.0), (3.0, 40.0), (20.0, 90.0)]
    )
    def test_matches_quadrature(self, lower: float, upper: float) -> None:
        samples = torch.linspace(lower, upper, 200001, dtype=_F64)
        numeric = torch.trapezoid(_law(samples), samples) / (upper - lower)
        mean = mean_u_plus(
            torch.tensor([lower], dtype=_F64),
            torch.tensor([upper], dtype=_F64),
            kappa=_KAPPA,
            E=_E,
        )
        torch.testing.assert_close(mean[0], numeric, rtol=1e-6, atol=0.0)

    @pytest.mark.parametrize("point", [4.0, 40.0])
    def test_zero_width_is_the_point_law(self, point: float) -> None:
        y = torch.tensor([point], dtype=_F64)
        torch.testing.assert_close(
            mean_u_plus(y, y, kappa=_KAPPA, E=_E), _law(y)
        )


class TestLayerNut:
    def test_zero_width_recovers_open_foam(self) -> None:
        nu = torch.tensor([1e-5, 1e-5], dtype=_F64)
        u_k = torch.tensor([0.05, 0.05], dtype=_F64)
        # y+ = 5 (sublayer) and y+ = 50 (log layer).
        centre = torch.tensor([1e-3, 1e-2], dtype=_F64)
        nut = layer_nut(
            nu,
            u_k,
            centre=centre,
            lower=centre,
            upper=centre,
            kappa=_KAPPA,
            E=_E,
        )
        expected = 1e-5 * (_KAPPA * 50.0 / math.log(_E * 50.0) - 1.0)
        torch.testing.assert_close(
            nut, torch.tensor([0.0, expected], dtype=_F64)
        )

    def test_wall_flux_carries_the_wall_shear(self) -> None:
        nu = torch.tensor([1e-5], dtype=_F64)
        u_k = torch.tensor([0.05], dtype=_F64)
        centre = torch.tensor([1e-4], dtype=_F64)
        upper = torch.tensor([3e-2], dtype=_F64)
        zero = torch.zeros(1, dtype=_F64)
        nut = layer_nut(
            nu,
            u_k,
            centre=centre,
            lower=zero,
            upper=upper,
            kappa=_KAPPA,
            E=_E,
        )
        scale = u_k / nu
        cell_speed = u_k * mean_u_plus(zero, upper * scale, kappa=_KAPPA, E=_E)
        # A centre at y+ = 0.5 under a cell reaching y+ = 150.
        assert bool((nut < 0).all()) and bool((nu + nut > 0).all())
        torch.testing.assert_close((nu + nut) * cell_speed / centre, u_k**2)

    def test_no_turbulence_gives_no_eddy_viscosity(self) -> None:
        nu = torch.tensor([1e-5], dtype=_F64)
        zero = torch.zeros(1, dtype=_F64)
        nut = layer_nut(
            nu,
            zero,
            centre=torch.tensor([1e-3], dtype=_F64),
            lower=zero,
            upper=torch.tensor([2e-3], dtype=_F64),
            kappa=_KAPPA,
            E=_E,
        )
        torch.testing.assert_close(nut, zero)


_PR = torch.tensor(0.7, dtype=_F64)
_PRT = torch.tensor(0.85, dtype=_F64)


def _thermal_law(y_plus: Tensor) -> Tensor:
    prat = _PR / _PRT
    jay = jayatilleke_p(prat)
    edge = y_plus_thermal(_KAPPA, _E, jay, prat, y_plus)
    logged = torch.log(_E * torch.clamp(y_plus, min=1e-12)) / _KAPPA
    return torch.where(y_plus > edge, _PRT * (logged + jay), _PR * y_plus)


class TestMeanTPlus:
    @pytest.mark.parametrize(
        ("lower", "upper"), [(0.0, 5.0), (0.0, 80.0), (3.0, 40.0), (20.0, 90.0)]
    )
    def test_matches_quadrature(self, lower: float, upper: float) -> None:
        samples = torch.linspace(lower, upper, 200001, dtype=_F64)
        numeric = torch.trapezoid(_thermal_law(samples), samples) / (
            upper - lower
        )
        mean = mean_t_plus(
            torch.tensor([lower], dtype=_F64),
            torch.tensor([upper], dtype=_F64),
            pr=_PR,
            prt=_PRT,
            kappa=_KAPPA,
            E=_E,
        )
        torch.testing.assert_close(mean[0], numeric, rtol=1e-6, atol=0.0)

    @pytest.mark.parametrize("point", [4.0, 40.0])
    def test_zero_width_is_the_point_law(self, point: float) -> None:
        y = torch.tensor([point], dtype=_F64)
        torch.testing.assert_close(
            mean_t_plus(y, y, pr=_PR, prt=_PRT, kappa=_KAPPA, E=_E),
            _thermal_law(y),
        )


class TestLayerAlphat:
    def test_zero_width_recovers_jayatilleke(self) -> None:
        nu = torch.tensor([1e-5, 1e-5], dtype=_F64)
        u_k = torch.tensor([0.05, 0.05], dtype=_F64)
        # y+ = 5 (thermal sublayer) and y+ = 50 (log layer).
        centre = torch.tensor([1e-3, 1e-2], dtype=_F64)
        alphat = layer_alphat(
            nu,
            u_k,
            centre=centre,
            lower=centre,
            upper=centre,
            pr=_PR,
            prt=_PRT,
            kappa=_KAPPA,
            E=_E,
        )
        jay = float(jayatilleke_p(_PR / _PRT))
        thermal = 0.85 * (math.log(_E * 50.0) / _KAPPA + jay)
        expected = 1e-5 * (50.0 / thermal - 1.0 / 0.7)
        torch.testing.assert_close(
            alphat, torch.tensor([0.0, expected], dtype=_F64)
        )

    def test_wall_flux_carries_the_wall_heat_flux(self) -> None:
        nu = torch.tensor([1e-5], dtype=_F64)
        u_k = torch.tensor([0.05], dtype=_F64)
        centre = torch.tensor([1e-4], dtype=_F64)
        upper = torch.tensor([3e-2], dtype=_F64)
        zero = torch.zeros(1, dtype=_F64)
        alphat = layer_alphat(
            nu,
            u_k,
            centre=centre,
            lower=zero,
            upper=upper,
            pr=_PR,
            prt=_PRT,
            kappa=_KAPPA,
            E=_E,
        )
        # Unit wall heat flux: the cell holds T_P = mean(T+) / u_k.
        scale = u_k / nu
        cell = (
            mean_t_plus(
                zero, upper * scale, pr=_PR, prt=_PRT, kappa=_KAPPA, E=_E
            )
            / u_k
        )
        conductivity = nu / _PR + alphat
        assert bool((alphat < 0).all()) and bool((conductivity > 0).all())
        torch.testing.assert_close(
            conductivity * cell / centre, torch.ones(1, dtype=_F64)
        )

    def test_no_turbulence_gives_no_thermal_diffusivity(self) -> None:
        nu = torch.tensor([1e-5], dtype=_F64)
        zero = torch.zeros(1, dtype=_F64)
        alphat = layer_alphat(
            nu,
            zero,
            centre=torch.tensor([1e-3], dtype=_F64),
            lower=zero,
            upper=torch.tensor([2e-3], dtype=_F64),
            pr=_PR,
            prt=_PRT,
            kappa=_KAPPA,
            E=_E,
        )
        torch.testing.assert_close(alphat, zero)


def _integrals(y1: Tensor, y2: Tensor, y_v: Tensor) -> tuple[Tensor, Tensor]:
    return layer_integrals(y1, y2, y_v)


@pytest.mark.gpu
def test_layer_integrals_match_cuda() -> None:
    y1 = torch.tensor([0.0, 0.1, 0.3], dtype=_F64)
    y2 = torch.tensor([0.4, 0.9, 0.3], dtype=_F64)
    y_v = torch.tensor([0.1, 0.3, math.inf], dtype=_F64)
    assert_matches_cuda(_integrals, y1, y2, y_v)
