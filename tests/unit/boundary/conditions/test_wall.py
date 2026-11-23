"""Turbulence wall functions on a flat domain wall."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import EmptyBC, ZeroGradientBC
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.conditions.wall import (
    AlphatWallFunctionBC,
    EpsilonWallFunctionBC,
    KqRWallFunctionBC,
    NutKWallFunctionBC,
    NutUSpaldingWallFunctionBC,
    OmegaWallFunctionBC,
    wall_cell_values,
)
from gridfoam.boundary.conditions.wall_law import (
    weighted_cell_mean,
    y_plus_lam,
    y_plus_thermal,
)
from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid._patch_faces import PatchFaces
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.utils.dimensions import dimless

_Y_MINUS = DomainBoundaryPatch.Y_MINUS
_EMPTY = (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS)
_NU = 1e-5
_Y = 0.125


def _uniform(grid: AxisProjectedGrid, value: float | list[float]) -> CellField:
    return CellField.uniform(grid, value, dimless)


def _patch(grid: AxisProjectedGrid) -> PatchFaces:
    return grid.patches[_Y_MINUS][0]


def _with_conditions(
    field: CellField, overrides: Mapping[PatchName, BoundaryCondition]
) -> CellField:
    conditions: dict[PatchName, BoundaryCondition] = {
        name: EmptyBC() if name in _EMPTY else ZeroGradientBC()
        for name in field.grid.patches
    }
    conditions.update(overrides)
    return field.with_boundary_conditions(conditions)


def _y_plus(k: float, cmu: float = 0.09) -> float:
    return cmu**0.25 * math.sqrt(k) * _Y / _NU


class TestKqR:
    def test_zero_gradient_coefficients(self) -> None:
        grid = make_grid()
        fraction, ref_v, ref_g = KqRWallFunctionBC().evaluate(
            _uniform(grid, 1.0), _patch(grid)
        )
        assert not bool(fraction.any())
        assert not bool(ref_v.any()) and not bool(ref_g.any())


class TestNutK:
    def test_laminar_layer_has_no_eddy_viscosity(self) -> None:
        grid = make_grid()
        k = (5.0 * _NU / _Y) ** 2 / 0.3
        assert _y_plus(k) < y_plus_lam(kappa=0.41, E=9.8)
        fraction, value, _ = NutKWallFunctionBC().evaluate(
            _uniform(grid, 0.0),
            _patch(grid),
            nu=_uniform(grid, _NU),
            k=_uniform(grid, k),
        )
        assert bool((fraction == 1.0).all())
        assert not bool(value.any())

    @pytest.mark.parametrize("k", [1e-3, 0.1])
    def test_log_layer_eddy_viscosity_of_the_cell_mean(self, k: float) -> None:
        grid = make_grid()
        _, value, _ = NutKWallFunctionBC().evaluate(
            _uniform(grid, 0.0),
            _patch(grid),
            nu=_uniform(grid, _NU),
            k=_uniform(grid, k),
        )
        # A domain wall cell spans [0, 2 y]; its value is the mean of the
        # two-layer law there, which the wall flux must turn into u_k^2.
        y_plus = _y_plus(k)
        y_v = y_plus_lam(kappa=0.41, E=9.8)
        top = 2.0 * y_plus

        def primitive(y: float) -> float:
            return y * (math.log(9.8 * y) - 1.0) / 0.41

        mean = (0.5 * y_v**2 + primitive(top) - primitive(y_v)) / top
        expected = _NU * (y_plus / mean - 1.0)
        torch.testing.assert_close(value, torch.full_like(value, expected))

    def test_negative_k_is_clamped(self) -> None:
        grid = make_grid()
        _, value, _ = NutKWallFunctionBC().evaluate(
            _uniform(grid, 0.0),
            _patch(grid),
            nu=_uniform(grid, _NU),
            k=_uniform(grid, -1.0),
        )
        assert not bool(value.any())


class TestOmega:
    @pytest.mark.parametrize("k", [1e-2, 1.0])
    def test_fully_turbulent_cell_matches_log_law(self, k: float) -> None:
        grid = make_grid()
        field = _with_conditions(
            _uniform(grid, 0.0), {_Y_MINUS: OmegaWallFunctionBC()}
        )
        result = wall_cell_values(
            field, nu=_uniform(grid, _NU), k=_uniform(grid, k)
        )
        assert result is not None
        values, has_wall = result
        assert has_wall.tolist() == [True] * 4 + [False] * 12
        # A domain wall cell's centroid is its centre, as in OpenFOAM.
        u_k = 0.09**0.25 * math.sqrt(k)
        expected = u_k / (0.3 * 0.41 * _Y)
        torch.testing.assert_close(
            values[:4], torch.full((4,), expected, dtype=grid.dtype)
        )

    def test_a_centre_on_the_wall_stays_finite(self) -> None:
        grid = make_grid()
        patch = _patch(grid)
        # The wall passes through the cell centre: the fluid part is
        # [0, h/2] and its centroid sits at h/4.
        on_wall = replace(patch, mag_d=torch.zeros_like(patch.mag_d))
        integral, weight = OmegaWallFunctionBC().face_integral(
            on_wall, nu=_uniform(grid, _NU), k=_uniform(grid, 1.0)
        )
        u_k = 0.09**0.25
        expected = u_k / (0.3 * 0.41 * 0.5 * _Y)
        torch.testing.assert_close(
            integral / weight, torch.full_like(weight, expected)
        )

    @pytest.mark.parametrize("k", [1e-4, 1e-2, 1.0])
    def test_matches_the_epsilon_wall_function(self, k: float) -> None:
        grid = make_grid()
        values = {}
        for condition in (OmegaWallFunctionBC(), EpsilonWallFunctionBC()):
            field = _with_conditions(_uniform(grid, 0.0), {_Y_MINUS: condition})
            result = wall_cell_values(
                field, nu=_uniform(grid, _NU), k=_uniform(grid, k)
            )
            assert result is not None
            values[type(condition)] = result[0]
        torch.testing.assert_close(
            values[OmegaWallFunctionBC] * 0.09 * k,
            values[EpsilonWallFunctionBC],
        )

    def test_viscous_sublayer_value(self) -> None:
        # Without k the centroid lies in the sublayer: 2 nu / (Cmu y^2).
        grid = make_grid()
        integral, weight = OmegaWallFunctionBC().face_integral(
            _patch(grid), nu=_uniform(grid, _NU), k=_uniform(grid, 0.0)
        )
        expected = 2.0 * _NU / (0.09 * _Y**2)
        torch.testing.assert_close(
            integral / weight, torch.full_like(weight, expected)
        )


class TestEpsilon:
    def test_evaluate_reads_adjacent_cells(self) -> None:
        grid = make_grid()
        cell_values = torch.arange(grid.num_cells, dtype=grid.dtype)
        fraction, value, _ = EpsilonWallFunctionBC().evaluate(
            _uniform(grid, 0.0), _patch(grid), cell_values=cell_values
        )
        assert bool((fraction == 1.0).all())
        assert value.tolist() == [0.0, 1.0, 2.0, 3.0]

    def test_zero_k_dissipates_nothing(self) -> None:
        grid = make_grid()
        integral, weight = EpsilonWallFunctionBC().face_integral(
            _patch(grid), nu=_uniform(grid, _NU), k=_uniform(grid, 0.0)
        )
        assert not bool(integral.any())
        torch.testing.assert_close(
            weight, torch.full_like(weight, 0.025 * 0.25)
        )

    def test_face_layer_spans_wall_cell(self) -> None:
        grid = make_grid()
        layer = EpsilonWallFunctionBC().face_layer(
            _patch(grid), nu=_uniform(grid, _NU), k=_uniform(grid, 0.0)
        )
        assert not bool(layer.u_k.any())
        torch.testing.assert_close(
            layer.centroid, torch.full_like(layer.centroid, _Y)
        )

    @pytest.mark.parametrize("k", [1e-2, 1.0])
    def test_fully_turbulent_cell_matches_log_law(self, k: float) -> None:
        grid = make_grid()
        field = _with_conditions(
            _uniform(grid, 0.0), {_Y_MINUS: EpsilonWallFunctionBC()}
        )
        result = wall_cell_values(
            field, nu=_uniform(grid, _NU), k=_uniform(grid, k)
        )
        assert result is not None
        values, has_wall = result
        assert has_wall.tolist() == [True] * 4 + [False] * 12
        # OpenFOAM's log-layer value at the centre of a domain wall cell.
        expected = 0.09**0.75 * k**1.5 / (0.41 * _Y)
        torch.testing.assert_close(
            values[:4], torch.full((4,), expected, dtype=grid.dtype)
        )
        assert not bool(values[4:].any())

    def test_sublayer_cell_uses_the_low_re_value(self) -> None:
        # y+ = 5 at the centre: OpenFOAM's 2 k nu / y^2.
        grid = make_grid()
        k = (5.0 * _NU / _Y) ** 2 / 0.3
        assert _y_plus(k) < y_plus_lam(kappa=0.41, E=9.8)
        integral, weight = EpsilonWallFunctionBC().face_integral(
            _patch(grid), nu=_uniform(grid, _NU), k=_uniform(grid, k)
        )
        expected = 2.0 * k * _NU / _Y**2
        torch.testing.assert_close(
            integral / weight, torch.full_like(weight, expected)
        )

    def test_no_epsilon_patch_returns_none(self) -> None:
        grid = make_grid()
        field = _with_conditions(_uniform(grid, 0.0), {})
        assert (
            wall_cell_values(
                field, nu=_uniform(grid, _NU), k=_uniform(grid, 1.0)
            )
            is None
        )

    def test_unbounded_field_returns_none(self) -> None:
        grid = make_grid()
        assert (
            wall_cell_values(
                _uniform(grid, 0.0),
                nu=_uniform(grid, _NU),
                k=_uniform(grid, 1.0),
            )
            is None
        )

    def test_weighted_cell_mean(self) -> None:
        total = torch.tensor([2.0, 0.0, 6.0])
        weight = torch.tensor([4.0, 0.0, 3.0])
        mean, has_wall = weighted_cell_mean(total, weight)
        assert mean.tolist() == [0.5, 0.0, 2.0]
        assert has_wall.tolist() == [True, False, True]


class TestSpalding:
    def test_still_flow_has_no_eddy_viscosity(self) -> None:
        grid = make_grid()
        _, value, _ = NutUSpaldingWallFunctionBC().evaluate(
            _uniform(grid, 0.0),
            _patch(grid),
            velocity=_uniform(grid, [0.0, 0.0, 0.0]),
            nu=_uniform(grid, _NU),
        )
        assert not bool(value.any())

    def test_wall_normal_velocity_is_ignored(self) -> None:
        grid = make_grid()
        _, value, _ = NutUSpaldingWallFunctionBC().evaluate(
            _uniform(grid, 0.0),
            _patch(grid),
            velocity=_uniform(grid, [0.0, 5.0, 0.0]),
            nu=_uniform(grid, _NU),
        )
        assert not bool(value.any())

    @pytest.mark.parametrize(
        ("speed", "n_iterations"),
        [
            (0.5, 200),
            (5.0, 200),
            pytest.param(
                5.0,
                25,
                marks=pytest.mark.xfail(
                    strict=True,
                    reason="from the laminar seed the default 25 Newton "
                    "steps stop far short of the Spalding root",
                ),
            ),
        ],
    )
    def test_friction_velocity_satisfies_spalding_law(
        self, speed: float, n_iterations: int
    ) -> None:
        grid = make_grid()
        _, nut, _ = NutUSpaldingWallFunctionBC(
            n_iterations=n_iterations, tolerance=1e-10
        ).evaluate(
            _uniform(grid, 0.0),
            _patch(grid),
            velocity=_uniform(grid, [speed, 0.0, 0.0]),
            nu=_uniform(grid, _NU),
        )
        assert isinstance(nut, Tensor)
        u_tau = torch.sqrt((nut + _NU) * speed / _Y)
        u_plus = speed / u_tau
        y_plus = _Y * u_tau / _NU
        ku = 0.41 * u_plus
        spalding = (
            u_plus
            + (torch.exp(ku) - 1.0 - ku - ku**2 / 2.0 - ku**3 / 6.0)  # pyrefly: ignore [bad-argument-type]
            / 9.8
        )
        torch.testing.assert_close(y_plus, spalding, rtol=1e-6, atol=0.0)
        assert bool((nut > 0).all())


class TestAlphat:
    def test_thin_layer_is_zero(self) -> None:
        grid = make_grid()
        _, value, _ = AlphatWallFunctionBC().evaluate(
            _uniform(grid, 0.0),
            _patch(grid),
            nu=_uniform(grid, _NU),
            k=_uniform(grid, 0.0),
        )
        assert not bool(value.any())

    def test_log_layer_matches_the_cell_mean_of_jayatilleke(self) -> None:
        # A domain wall cell spans [0, 2 y]; its value is the mean of the
        # thermal law there, which the wall flux must turn into q_w.
        grid = make_grid()
        k = 0.1
        _, value, _ = AlphatWallFunctionBC().evaluate(
            _uniform(grid, 0.0),
            _patch(grid),
            nu=_uniform(grid, _NU),
            k=_uniform(grid, k),
        )
        prat = 0.7 / 0.85
        jay = 9.24 * (prat**0.75 - 1.0) * (1.0 + 0.28 * math.exp(-0.007 * prat))
        edge = float(
            y_plus_thermal(
                0.41, 9.8, torch.tensor(jay), torch.tensor(prat), value
            )
        )
        y_plus = _y_plus(k)
        top = 2.0 * y_plus
        assert top > edge

        def primitive(y: float) -> float:
            return 0.85 * (y * (math.log(9.8 * y) - 1.0) / 0.41 + jay * y)

        mean = (0.7 * 0.5 * edge**2 + primitive(top) - primitive(edge)) / top
        expected = _NU * (y_plus / mean - 1.0 / 0.7)
        torch.testing.assert_close(value, torch.full_like(value, expected))

    def test_prandtl_override(self) -> None:
        grid = make_grid()
        condition = AlphatWallFunctionBC()
        common = {"nu": _uniform(grid, _NU), "k": _uniform(grid, 0.1)}
        _, default, _ = condition.evaluate(
            _uniform(grid, 0.0), _patch(grid), **common
        )
        _, explicit, _ = condition.evaluate(
            _uniform(grid, 0.0), _patch(grid), pr=0.7, prt=0.85, **common
        )
        _, other, _ = condition.evaluate(
            _uniform(grid, 0.0), _patch(grid), pr=5.0, **common
        )
        torch.testing.assert_close(default, explicit)
        assert not torch.allclose(default, other)


class TestErrorHandling:
    def test_kqr_needs_scalar(self) -> None:
        grid = make_grid()
        with pytest.raises(ValueError, match="must be scalar"):
            KqRWallFunctionBC().evaluate(
                _uniform(grid, [1.0, 0.0, 0.0]), _patch(grid)
            )

    @pytest.mark.parametrize("which", ["nu", "k"])
    def test_nutk_needs_scalar_inputs(self, which: str) -> None:
        grid = make_grid()
        inputs = {
            name: _uniform(grid, [1.0, 1.0, 1.0] if name == which else 1.0)
            for name in ("nu", "k")
        }
        with pytest.raises(ValueError, match=f"scalar {which}"):
            NutKWallFunctionBC().evaluate(
                _uniform(grid, 0.0), _patch(grid), **inputs
            )

    def test_spalding_needs_vector_velocity(self) -> None:
        grid = make_grid()
        with pytest.raises(ValueError, match="vector U"):
            NutUSpaldingWallFunctionBC().evaluate(
                _uniform(grid, 0.0),
                _patch(grid),
                velocity=_uniform(grid, 1.0),
                nu=_uniform(grid, _NU),
            )


def _nut(grid: AxisProjectedGrid) -> Tensor:
    speed = 1.0 + grid.cell_centers[:, 0]
    velocity = torch.stack(
        (speed, torch.zeros_like(speed), torch.zeros_like(speed)), dim=-1
    )
    _, value, _ = NutUSpaldingWallFunctionBC().evaluate(
        CellField.uniform(grid, 0.0, dimless),
        _patch(grid),
        velocity=CellField(grid, velocity, dimless),
        nu=CellField.uniform(grid, _NU, dimless),
    )
    return value


@pytest.mark.gpu
def test_spalding_matches_cuda() -> None:
    assert_matches_cuda(_nut, make_grid())
