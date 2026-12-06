"""Wall-law helpers: sublayer edge, layer and cell means, nut and alphat."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from torch import Tensor

from gridfoam.boundary.conditions.wall_law import (
    jayatilleke_p,
    layer_alphat,
    layer_nut,
    mean_t_plus,
    mean_u_plus,
    weighted_cell_mean,
    y_plus_laminar,
    y_plus_thermal,
)

_F64 = torch.float64
_KAPPA = 0.41
_E = 9.8
_PR = torch.tensor(0.7, dtype=_F64)
_PRT = torch.tensor(0.85, dtype=_F64)


# Wall-cell inputs: nu = 1e-5 and u_k = 0.05, so y+ = 5000 y.
_NU = torch.tensor([1e-5], dtype=_F64)
_U_K = torch.tensor([0.05], dtype=_F64)
_ZERO = torch.zeros(1, dtype=_F64)


def _values(*values: float) -> Tensor:
    return torch.tensor(values, dtype=_F64)


def _mean_u(lower: Tensor, upper: Tensor) -> Tensor:
    """Mean ``u+`` over ``[lower, upper]`` with this file's constants."""
    return mean_u_plus(lower, upper, kappa=_KAPPA, E=_E)


def _mean_t(lower: Tensor, upper: Tensor) -> Tensor:
    """Mean ``T+`` over ``[lower, upper]`` with this file's constants."""
    return mean_t_plus(lower, upper, pr=_PR, prt=_PRT, kappa=_KAPPA, E=_E)


def _nut(
    nu: Tensor, u_k: Tensor, *, centre: Tensor, lower: Tensor, upper: Tensor
) -> Tensor:
    """``layer_nut`` with this file's constants."""
    return layer_nut(
        nu, u_k, centre=centre, lower=lower, upper=upper, kappa=_KAPPA, E=_E
    )


def _alphat(
    nu: Tensor, u_k: Tensor, *, centre: Tensor, lower: Tensor, upper: Tensor
) -> Tensor:
    """``layer_alphat`` with this file's constants."""
    return layer_alphat(
        nu,
        u_k,
        centre=centre,
        lower=lower,
        upper=upper,
        pr=_PR,
        prt=_PRT,
        kappa=_KAPPA,
        E=_E,
    )


def _law(y_plus: Tensor) -> Tensor:
    """Two-layer velocity law ``u+ = y+`` or ``ln(E y+)/kappa``."""
    y_v = y_plus_laminar(kappa=_KAPPA, E=_E, like=y_plus)
    logged = torch.log(_E * torch.clamp(y_plus, min=1e-12)) / _KAPPA
    return torch.where(y_plus > y_v, logged, y_plus)


def _thermal_law(y_plus: Tensor) -> Tensor:
    """Two-layer thermal law with the Jayatilleke offset."""
    prat = _PR / _PRT
    jay = jayatilleke_p(prat)
    edge = y_plus_thermal(_KAPPA, _E, jay, prat, y_plus)
    logged = torch.log(_E * torch.clamp(y_plus, min=1e-12)) / _KAPPA
    return torch.where(y_plus > edge, _PRT * (logged + jay), _PR * y_plus)


_LAWS = [
    pytest.param(_mean_u, _law, id="u+"),
    pytest.param(_mean_t, _thermal_law, id="T+"),
]
type _Mean = Callable[[Tensor, Tensor], Tensor]
type _Law = Callable[[Tensor], Tensor]


class TestNumerics:
    def test_weighted_cell_mean_is_zero_where_weight_is_zero(self) -> None:
        total = torch.tensor([2.0, 0.0, 6.0])
        weight = torch.tensor([4.0, 0.0, 3.0])
        mean, has_wall = weighted_cell_mean(total, weight)
        assert mean.tolist() == [0.5, 0.0, 2.0]
        assert has_wall.tolist() == [True, False, True]

    @pytest.mark.parametrize(("kappa", "e"), [(0.41, 9.8), (0.4, 9.0)])
    def test_y_plus_laminar_is_log_law_fixed_point(
        self, kappa: float, e: float
    ) -> None:
        value = float(y_plus_laminar(kappa=kappa, E=e, like=_ZERO))
        assert value == pytest.approx(math.log(e * value) / kappa, rel=1e-3)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_y_plus_laminar_is_scalar_with_dtype_of_like(
        self, dtype: torch.dtype
    ) -> None:
        like = torch.zeros(3, dtype=dtype)
        value = y_plus_laminar(kappa=0.41, E=9.8, like=like)
        assert value.dtype == dtype
        assert value.shape == ()
        assert float(value) == pytest.approx(11.53, abs=0.01)

    @pytest.mark.parametrize(("mean", "law"), _LAWS)
    @pytest.mark.parametrize(
        ("lower", "upper"), [(0.0, 5.0), (0.0, 80.0), (3.0, 40.0), (20.0, 90.0)]
    )
    def test_layer_mean_matches_quadrature(
        self, mean: _Mean, law: _Law, lower: float, upper: float
    ) -> None:
        samples = torch.linspace(lower, upper, 200001, dtype=_F64)
        numeric = torch.trapezoid(law(samples), samples) / (upper - lower)
        value = mean(_values(lower), _values(upper))
        torch.testing.assert_close(value[0], numeric, rtol=1e-6, atol=0.0)

    @pytest.mark.parametrize(("mean", "law"), _LAWS)
    @pytest.mark.parametrize("point", [4.0, 40.0])
    def test_layer_mean_of_zero_width_is_the_point_law(
        self, mean: _Mean, law: _Law, point: float
    ) -> None:
        y = _values(point)
        torch.testing.assert_close(mean(y, y), law(y))

    def test_layer_nut_of_zero_width_recovers_open_foam(self) -> None:
        # y+ = 5 (sublayer) and y+ = 50 (log layer).
        centre = _values(1e-3, 1e-2)
        nut = _nut(
            _NU.expand(2),
            _U_K.expand(2),
            centre=centre,
            lower=centre,
            upper=centre,
        )
        expected = 1e-5 * (_KAPPA * 50.0 / math.log(_E * 50.0) - 1.0)
        torch.testing.assert_close(nut, _values(0.0, expected))

    def test_layer_nut_wall_flux_carries_the_wall_shear(self) -> None:
        # A centre at y+ = 0.5 under a cell reaching y+ = 150.
        centre, upper = _values(1e-4), _values(3e-2)
        nut = _nut(_NU, _U_K, centre=centre, lower=_ZERO, upper=upper)
        cell_speed = _U_K * _mean_u(_ZERO, upper * _U_K / _NU)
        assert bool((nut < 0).all()) and bool((_NU + nut > 0).all())
        torch.testing.assert_close((_NU + nut) * cell_speed / centre, _U_K**2)

    def test_layer_alphat_of_zero_width_recovers_jayatilleke(self) -> None:
        # y+ = 5 (thermal sublayer) and y+ = 50 (log layer).
        centre = _values(1e-3, 1e-2)
        alphat = _alphat(
            _NU.expand(2),
            _U_K.expand(2),
            centre=centre,
            lower=centre,
            upper=centre,
        )
        jay = float(jayatilleke_p(_PR / _PRT))
        thermal = 0.85 * (math.log(_E * 50.0) / _KAPPA + jay)
        expected = 1e-5 * (50.0 / thermal - 1.0 / 0.7)
        torch.testing.assert_close(alphat, _values(0.0, expected))

    def test_layer_alphat_wall_flux_carries_the_heat_flux(self) -> None:
        # Unit wall heat flux: the cell holds T_P = mean(T+) / u_k.
        centre, upper = _values(1e-4), _values(3e-2)
        alphat = _alphat(_NU, _U_K, centre=centre, lower=_ZERO, upper=upper)
        cell = _mean_t(_ZERO, upper * _U_K / _NU) / _U_K
        conductivity = _NU / _PR + alphat
        assert bool((alphat < 0).all()) and bool((conductivity > 0).all())
        torch.testing.assert_close(conductivity * cell / centre, _values(1.0))

    @pytest.mark.parametrize("layer", [_nut, _alphat], ids=["nut", "alphat"])
    def test_layer_without_turbulence_is_zero(
        self,
        layer: Callable[..., Tensor],
    ) -> None:
        value = layer(
            _NU, _ZERO, centre=_values(1e-3), lower=_ZERO, upper=_values(2e-3)
        )
        torch.testing.assert_close(value, _ZERO)


def _layer_nut(
    nu: Tensor, u_k: Tensor, centre: Tensor, upper: Tensor
) -> Tensor:
    return _nut(
        nu, u_k, centre=centre, lower=torch.zeros_like(centre), upper=upper
    )


@pytest.mark.gpu
def test_layer_nut_matches_cuda() -> None:
    assert_matches_cuda(
        _layer_nut,
        _values(1e-5, 1e-5, 1e-5),
        _values(0.0, 0.05, 0.2),
        _values(1e-4, 1e-3, 1e-2),
        _values(2e-3, 2e-2, 2e-2),
    )
