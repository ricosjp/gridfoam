"""Turbulence wall functions on a flat domain wall."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import replace

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.fields import uniform_field
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import EmptyBC, ZeroGradientBC
from gridfoam.boundary.conditions.interfaces import (
    BoundaryCondition,
    IWallCellFunction,
)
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
    y_plus_laminar,
    y_plus_thermal,
)
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.utils.dimensions import dimless

_Y_MINUS = DomainBoundaryPatch.Y_MINUS
_EMPTY = (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS)
_NU = 1e-5
_Y = 0.125
# k whose wall cell center sits at y+ = 5, inside the viscous sublayer.
_K_SUBLAYER = (5.0 * _NU / _Y) ** 2 / 0.3
_Y_PLUS_LAM = float(
    y_plus_laminar(kappa=0.41, E=9.8, like=torch.zeros((), dtype=torch.float64))
)


def _patch(grid: AxisProjectedGrid) -> PatchFaces:
    return grid.patches[_Y_MINUS][0]


def _cell_value(
    condition: IWallCellFunction,
    grid: AxisProjectedGrid,
    k: float,
    patch: PatchFaces | None = None,
) -> Tensor:
    """Wall-cell value from one face: the face integral over its weight."""
    face = _patch(grid) if patch is None else patch
    integral, weight = condition.face_integral(
        face, nu=uniform_field(grid, _NU), k=uniform_field(grid, k)
    )
    return integral / weight


def _with_conditions(
    field: CellField, overrides: Mapping[PatchName, BoundaryCondition]
) -> CellField:
    conditions: dict[PatchName, BoundaryCondition] = {
        name: EmptyBC() if name in _EMPTY else ZeroGradientBC()
        for name in field.grid.patches
    }
    conditions.update(overrides)
    return field.with_boundary_conditions(conditions)


def _wall_values(
    grid: AxisProjectedGrid,
    overrides: Mapping[PatchName, BoundaryCondition],
    k: float = 1.0,
) -> tuple[Tensor, Tensor] | None:
    """``wall_cell_values`` of a zero field with ``overrides`` applied."""
    field = _with_conditions(uniform_field(grid, 0.0), overrides)
    return wall_cell_values(
        field, nu=uniform_field(grid, _NU), k=uniform_field(grid, k)
    )


def _y_plus(k: float, cmu: float = 0.09) -> float:
    return cmu**0.25 * math.sqrt(k) * _Y / _NU


def _jayatilleke_alphat(k: float, *, pr: float, prt: float) -> float:
    """Wall ``alphat`` from the Jayatilleke law averaged over ``[0, 2 y]``.

    The law is ``Pr y+`` below the thermal sublayer edge and
    ``Prt (ln(E y+) / kappa + P)`` above it; the wall flux turns the mean
    of that law over the domain wall cell into ``alphat``.
    """
    prat = pr / prt
    jay = 9.24 * (prat**0.75 - 1.0) * (1.0 + 0.28 * math.exp(-0.007 * prat))
    like = torch.zeros((), dtype=torch.float64)
    edge = float(
        y_plus_thermal(0.41, 9.8, torch.tensor(jay), torch.tensor(prat), like)
    )
    y_plus = _y_plus(k)
    top = 2.0 * y_plus
    assert top > edge

    def primitive(y: float) -> float:
        return prt * (y * (math.log(9.8 * y) - 1.0) / 0.41 + jay * y)

    mean = (pr * 0.5 * edge**2 + primitive(top) - primitive(edge)) / top
    return _NU * (y_plus / mean - 1.0 / pr)


def _vector(grid: AxisProjectedGrid) -> CellField:
    return uniform_field(grid, [1.0, 1.0, 1.0])


def _kqr_on_a_vector(grid: AxisProjectedGrid) -> object:
    return KqRWallFunctionBC().evaluate(_vector(grid), _patch(grid))


def _nutk_with_vector_nu(grid: AxisProjectedGrid) -> object:
    return NutKWallFunctionBC().evaluate(
        uniform_field(grid, 0.0),
        _patch(grid),
        nu=_vector(grid),
        k=uniform_field(grid, 1.0),
    )


def _nutk_with_vector_k(grid: AxisProjectedGrid) -> object:
    return NutKWallFunctionBC().evaluate(
        uniform_field(grid, 0.0),
        _patch(grid),
        nu=uniform_field(grid, 1.0),
        k=_vector(grid),
    )


def _spalding_with_scalar_velocity(grid: AxisProjectedGrid) -> object:
    return NutUSpaldingWallFunctionBC().evaluate(
        uniform_field(grid, 0.0),
        _patch(grid),
        velocity=uniform_field(grid, 1.0),
        nu=uniform_field(grid, _NU),
    )


class TestErrorHandling:
    @pytest.mark.parametrize(
        ("evaluate", "message"),
        [
            (_kqr_on_a_vector, "must be scalar"),
            (_nutk_with_vector_nu, "scalar nu"),
            (_nutk_with_vector_k, "scalar k"),
            (_spalding_with_scalar_velocity, "vector U"),
        ],
        ids=["kqr", "nutk-nu", "nutk-k", "spalding"],
    )
    def test_wrong_input_shape_raises(
        self,
        grid: AxisProjectedGrid,
        evaluate: Callable[[AxisProjectedGrid], object],
        message: str,
    ) -> None:
        with pytest.raises(ValueError, match=message):
            evaluate(grid)


class TestNumerics:
    def test_kqr_is_zero_gradient(self, grid: AxisProjectedGrid) -> None:
        fraction, ref_v, ref_g = KqRWallFunctionBC().evaluate(
            uniform_field(grid, 1.0), _patch(grid)
        )
        assert not bool(fraction.any())
        assert not bool(ref_v.any()) and not bool(ref_g.any())

    def test_nutk_in_the_laminar_layer_is_zero(
        self, grid: AxisProjectedGrid
    ) -> None:
        assert _y_plus(_K_SUBLAYER) < _Y_PLUS_LAM
        fraction, value, _ = NutKWallFunctionBC().evaluate(
            uniform_field(grid, 0.0),
            _patch(grid),
            nu=uniform_field(grid, _NU),
            k=uniform_field(grid, _K_SUBLAYER),
        )
        assert bool((fraction == 1.0).all())
        assert not bool(value.any())

    @pytest.mark.parametrize("k", [1e-3, 0.1])
    def test_nutk_in_the_log_layer_is_the_cell_mean(
        self, grid: AxisProjectedGrid, k: float
    ) -> None:
        _, value, _ = NutKWallFunctionBC().evaluate(
            uniform_field(grid, 0.0),
            _patch(grid),
            nu=uniform_field(grid, _NU),
            k=uniform_field(grid, k),
        )
        # A domain wall cell spans [0, 2 y]; its value is the mean of the
        # two-layer law there, which the wall flux must turn into u_k^2.
        y_plus = _y_plus(k)
        y_v = _Y_PLUS_LAM
        top = 2.0 * y_plus

        def primitive(y: float) -> float:
            return y * (math.log(9.8 * y) - 1.0) / 0.41

        mean = (0.5 * y_v**2 + primitive(top) - primitive(y_v)) / top
        expected = _NU * (y_plus / mean - 1.0)
        torch.testing.assert_close(value, torch.full_like(value, expected))

    def test_nutk_with_negative_k_is_zero(
        self, grid: AxisProjectedGrid
    ) -> None:
        _, value, _ = NutKWallFunctionBC().evaluate(
            uniform_field(grid, 0.0),
            _patch(grid),
            nu=uniform_field(grid, _NU),
            k=uniform_field(grid, -1.0),
        )
        assert not bool(value.any())

    @pytest.mark.parametrize(
        ("condition", "log_law"),
        [
            # OpenFOAM's log-layer values at the center of a domain wall cell;
            # a domain wall cell's centroid is its center.
            (
                OmegaWallFunctionBC(),
                lambda k: 0.09**0.25 * math.sqrt(k) / (0.3 * 0.41 * _Y),
            ),
            (
                EpsilonWallFunctionBC(),
                lambda k: 0.09**0.75 * k**1.5 / (0.41 * _Y),
            ),
        ],
        ids=["omega", "epsilon"],
    )
    @pytest.mark.parametrize("k", [1e-2, 1.0])
    def test_fully_turbulent_wall_cell_matches_log_law(
        self,
        grid: AxisProjectedGrid,
        condition: BoundaryCondition,
        log_law: Callable[[float], float],
        k: float,
    ) -> None:
        result = _wall_values(grid, {_Y_MINUS: condition}, k)
        assert result is not None
        values, has_wall = result
        assert has_wall.tolist() == [True] * 4 + [False] * 12
        torch.testing.assert_close(
            values[:4], torch.full((4,), log_law(k), dtype=grid.dtype)
        )
        assert not bool(values[4:].any())

    def test_omega_with_a_center_on_the_wall_stays_finite(
        self, grid: AxisProjectedGrid
    ) -> None:
        # The wall passes through the cell center: the fluid part is
        # [0, h/2] and its centroid sits at h/4.
        patch = _patch(grid)
        on_wall = replace(patch, mag_d=torch.zeros_like(patch.mag_d))
        value = _cell_value(OmegaWallFunctionBC(), grid, 1.0, on_wall)
        expected = 0.09**0.25 / (0.3 * 0.41 * 0.5 * _Y)
        torch.testing.assert_close(value, torch.full_like(value, expected))

    @pytest.mark.parametrize("k", [1e-4, 1e-2, 1.0])
    def test_omega_matches_the_epsilon_wall_function(
        self, grid: AxisProjectedGrid, k: float
    ) -> None:
        omega = _wall_values(grid, {_Y_MINUS: OmegaWallFunctionBC()}, k)
        epsilon = _wall_values(grid, {_Y_MINUS: EpsilonWallFunctionBC()}, k)
        assert omega is not None and epsilon is not None
        torch.testing.assert_close(omega[0] * 0.09 * k, epsilon[0])

    def test_omega_without_k_uses_viscous_sublayer_value(
        self, grid: AxisProjectedGrid
    ) -> None:
        # Without k the centroid lies in the sublayer: 2 nu / (Cmu y^2).
        value = _cell_value(OmegaWallFunctionBC(), grid, 0.0)
        expected = 2.0 * _NU / (0.09 * _Y**2)
        torch.testing.assert_close(value, torch.full_like(value, expected))

    def test_epsilon_evaluate_fixes_supplied_wall_cell_values(
        self, grid: AxisProjectedGrid
    ) -> None:
        cell_values = torch.arange(grid.num_cells, dtype=grid.dtype)
        fraction, value, _ = EpsilonWallFunctionBC().evaluate(
            uniform_field(grid, 0.0), _patch(grid), cell_values=cell_values
        )
        assert bool((fraction == 1.0).all())
        assert value.tolist() == [0.0, 1.0, 2.0, 3.0]

    def test_epsilon_without_k_dissipates_nothing(
        self, grid: AxisProjectedGrid
    ) -> None:
        integral, weight = EpsilonWallFunctionBC().face_integral(
            _patch(grid),
            nu=uniform_field(grid, _NU),
            k=uniform_field(grid, 0.0),
        )
        assert not bool(integral.any())
        torch.testing.assert_close(
            weight, torch.full_like(weight, 0.025 * 0.25)
        )

    def test_epsilon_face_layer_spans_the_wall_cell(
        self, grid: AxisProjectedGrid
    ) -> None:
        layer = EpsilonWallFunctionBC().face_layer(
            _patch(grid),
            nu=uniform_field(grid, _NU),
            k=uniform_field(grid, 0.0),
        )
        assert not bool(layer.u_k.any())
        torch.testing.assert_close(
            layer.centroid, torch.full_like(layer.centroid, _Y)
        )

    def test_epsilon_in_the_sublayer_uses_the_low_re_value(
        self, grid: AxisProjectedGrid
    ) -> None:
        # y+ = 5 at the center: OpenFOAM's 2 k nu / y^2.
        assert _y_plus(_K_SUBLAYER) < _Y_PLUS_LAM
        value = _cell_value(EpsilonWallFunctionBC(), grid, _K_SUBLAYER)
        expected = 2.0 * _K_SUBLAYER * _NU / _Y**2
        torch.testing.assert_close(value, torch.full_like(value, expected))

    def test_wall_cell_values_without_wall_function_patch_is_none(
        self, grid: AxisProjectedGrid
    ) -> None:
        assert _wall_values(grid, {}) is None

    def test_wall_cell_values_without_boundary_conditions_is_none(
        self, grid: AxisProjectedGrid
    ) -> None:
        assert (
            wall_cell_values(
                uniform_field(grid, 0.0),
                nu=uniform_field(grid, _NU),
                k=uniform_field(grid, 1.0),
            )
            is None
        )

    @pytest.mark.parametrize(
        "velocity",
        [[0.0, 0.0, 0.0], [0.0, 5.0, 0.0]],
        ids=["still", "wall-normal"],
    )
    def test_spalding_without_tangential_flow_is_zero(
        self, grid: AxisProjectedGrid, velocity: list[float]
    ) -> None:
        _, value, _ = NutUSpaldingWallFunctionBC().evaluate(
            uniform_field(grid, 0.0),
            _patch(grid),
            velocity=uniform_field(grid, velocity),
            nu=uniform_field(grid, _NU),
        )
        assert not bool(value.any())

    def test_spalding_converges_from_a_stored_boundary_value(
        self, grid: AxisProjectedGrid
    ) -> None:
        law = NutUSpaldingWallFunctionBC(n_iterations=200, tolerance=1e-10)
        cold = uniform_field(grid, 0.0)
        warm = correct_boundary(
            _with_conditions(uniform_field(grid, 0.001), {})
        )
        velocity = uniform_field(grid, [5.0, 0.0, 0.0])
        nu = uniform_field(grid, _NU)
        _, reference, _ = law.evaluate(
            cold, _patch(grid), velocity=velocity, nu=nu
        )
        _, result, _ = law.evaluate(
            warm, _patch(grid), velocity=velocity, nu=nu
        )
        assert bool((reference > 0).all())
        torch.testing.assert_close(result, reference)

    @pytest.mark.parametrize(
        ("speed", "n_iterations"),
        [(0.5, 200), (5.0, 200), (1e-6, 10), (0.5, 10), (5.0, 10), (50.0, 10)],
    )
    def test_spalding_friction_velocity_satisfies_the_law(
        self, grid: AxisProjectedGrid, speed: float, n_iterations: int
    ) -> None:
        """A cold start reaches the root within OpenFOAM's ten steps.

        No ``nut`` is stored, so the solve seeds from the log law where the
        laminar ``y+`` is above the sublayer.
        """
        _, nut, _ = NutUSpaldingWallFunctionBC(
            n_iterations=n_iterations, tolerance=1e-10
        ).evaluate(
            uniform_field(grid, 0.0),
            _patch(grid),
            velocity=uniform_field(grid, [speed, 0.0, 0.0]),
            nu=uniform_field(grid, _NU),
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

    def test_alphat_without_k_is_zero(self, grid: AxisProjectedGrid) -> None:
        _, value, _ = AlphatWallFunctionBC().evaluate(
            uniform_field(grid, 0.0),
            _patch(grid),
            nu=uniform_field(grid, _NU),
            k=uniform_field(grid, 0.0),
        )
        assert not bool(value.any())

    def test_alphat_in_the_log_layer_is_the_jayatilleke_mean(
        self, grid: AxisProjectedGrid
    ) -> None:
        # A domain wall cell spans [0, 2 y]; its value is the mean of the
        # thermal law there, which the wall flux must turn into q_w.
        k = 0.1
        _, value, _ = AlphatWallFunctionBC().evaluate(
            uniform_field(grid, 0.0),
            _patch(grid),
            nu=uniform_field(grid, _NU),
            k=uniform_field(grid, k),
        )
        expected = _jayatilleke_alphat(k, pr=0.7, prt=0.85)
        torch.testing.assert_close(value, torch.full_like(value, expected))

    def test_alphat_defaults_match_explicit_prandtl_numbers(
        self, grid: AxisProjectedGrid
    ) -> None:
        condition = AlphatWallFunctionBC()
        nu, k = uniform_field(grid, _NU), uniform_field(grid, 0.1)
        _, default, _ = condition.evaluate(
            uniform_field(grid, 0.0), _patch(grid), nu=nu, k=k
        )
        _, explicit, _ = condition.evaluate(
            uniform_field(grid, 0.0), _patch(grid), pr=0.7, prt=0.85, nu=nu, k=k
        )
        _, other, _ = condition.evaluate(
            uniform_field(grid, 0.0), _patch(grid), pr=5.0, nu=nu, k=k
        )
        torch.testing.assert_close(default, explicit)
        expected = _jayatilleke_alphat(0.1, pr=5.0, prt=0.85)
        torch.testing.assert_close(other, torch.full_like(other, expected))


def _nut(grid: AxisProjectedGrid) -> Tensor:
    speed = 1.0 + grid.cell_centers[:, 0]
    velocity = torch.stack(
        (speed, torch.zeros_like(speed), torch.zeros_like(speed)), dim=-1
    )
    _, value, _ = NutUSpaldingWallFunctionBC().evaluate(
        uniform_field(grid, 0.0),
        _patch(grid),
        velocity=CellField(grid, velocity, dimless),
        nu=uniform_field(grid, _NU),
    )
    return value


@pytest.mark.gpu
def test_spalding_matches_cuda() -> None:
    assert_matches_cuda(_nut, make_grid())
