"""Spalart-Allmaras modified-viscosity transport."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
import torch
from pydantic import TypeAdapter
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.equation.context import SolverContext
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config.property import (
    SpalartAllmarasTurbulence,
    TurbulenceConfig,
)
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import NU_TILDA, FieldName
from gridfoam.meta.term_names import destruction_name
from gridfoam.physics.turbulence.factory import make_turbulence
from gridfoam.physics.turbulence.interfaces import ITurbulenceModel
from gridfoam.physics.turbulence.state import store_old_time

if TYPE_CHECKING:
    from tests.unit.physics.turbulence.conftest import ShearFlow

DTYPE = torch.float64
ADAPTER: TypeAdapter[TurbulenceConfig] = TypeAdapter(TurbulenceConfig)
NU, DISTANCE, RATE = 1e-3, 0.1, 2.0


def _config(**extra: object) -> SpalartAllmarasTurbulence:
    model = ADAPTER.validate_python(
        {"simulationType": "RAS", "model": "SpalartAllmaras", **extra}
    )
    assert isinstance(model, SpalartAllmarasTurbulence)
    return model


def _transport(
    config: SpalartAllmarasTurbulence,
    schemes: FvDiscretization,
    solution: SolverProvider,
) -> ITurbulenceModel:
    return make_turbulence(config, SolverContext(schemes, solution))


def _uniform(cells: int, value: float) -> Tensor:
    return torch.full((cells,), value, dtype=DTYPE)


def _wall_destruction(
    model: SpalartAllmarasTurbulence, tilda: Tensor, stilda: Tensor
) -> Tensor:
    """``fw`` of the Spalart-Allmaras paper for a uniform wall distance."""
    r = torch.clamp(tilda / (stilda * (model.kappa * DISTANCE) ** 2), max=10.0)
    g = r + model.Cw2 * (r**6 - r)
    cw3 = model.Cw3**6
    return g * ((1.0 + cw3) / (g**6 + cw3)) ** (1.0 / 6.0)


def _sources(
    model: SpalartAllmarasTurbulence, tilda: Tensor, *, ft2: bool
) -> tuple[Tensor, Tensor]:
    """Production ``P`` and destruction coefficient ``D`` at ``tilda``."""
    chi = tilda / NU
    fv1 = chi**3 / (chi**3 + model.Cv1**3)
    fv2 = 1.0 - chi / (1.0 + chi * fv1)
    stilda = torch.clamp(
        RATE + fv2 * tilda / (model.kappa * DISTANCE) ** 2,
        min=model.Cs * RATE,
    )
    cw1 = model.Cb1 / model.kappa**2 + (1.0 + model.Cb2) / model.sigma_nut
    fw = _wall_destruction(model, tilda, stilda)
    ft2_value = model.Ct3 * torch.exp(-model.Ct4 * chi**2) if ft2 else chi * 0.0
    production = model.Cb1 * stilda * tilda * (1.0 - ft2_value)
    destruction = (
        (cw1 * fw - model.Cb1 / model.kappa**2 * ft2_value)
        * tilda
        / DISTANCE**2
    )
    return production, destruction


def _net_slope(
    model: SpalartAllmarasTurbulence, tilda: float
) -> tuple[float, float]:
    """``D`` and ``-dN/dnuTilda`` of the net source ``N = P - D nuTilda``."""
    value = torch.tensor(tilda, dtype=DTYPE, requires_grad=True)
    production, destruction = _sources(model, value, ft2=False)
    (slope,) = torch.autograd.grad(production - destruction * value, value)
    return float(destruction), -float(slope)


def _residual(model: SpalartAllmarasTurbulence, tilda: Tensor) -> Tensor:
    """Net source ``P - D nuTilda`` per cell."""
    production, destruction = _sources(model, tilda, ft2=False)
    return production - destruction * tilda


def _newton_step(
    model: SpalartAllmarasTurbulence,
    tilda: float,
    *,
    ft2: bool,
    dt: float | None = None,
) -> float:
    """One uniform ``nuTilda`` update with the Newton source split.

    The implicit coefficient is ``a = max(D, -dN/dnuTilda)`` with the net
    source ``N = P - D nuTilda``, and ``(a - D) nuTilda`` joins the
    explicit source.
    """
    value = torch.tensor(tilda, dtype=DTYPE, requires_grad=True)
    production, destruction = _sources(model, value, ft2=ft2)
    (slope,) = torch.autograd.grad(production - destruction * value, value)
    implicit = max(float(destruction), -float(slope))
    source = float(production) + (implicit - float(destruction)) * tilda
    if dt is None:
        return source / implicit
    return (tilda / dt + source) / (1.0 / dt + implicit)


class TestErrorHandling:
    def test_modified_viscosity_is_required(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        with pytest.raises(ValueError, match="nuTilda must be a scalar"):
            _transport(_config(), schemes, solution).correct(
                flow.velocity(), flow.phi(), flow.state(distance=DISTANCE)
            )

    def test_modified_viscosity_must_carry_its_name(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        state = flow.state(nu_tilda=1e-3, distance=DISTANCE)
        tilda = state.get(NU_TILDA)
        assert tilda is not None
        wrong = state.with_transported(
            {NU_TILDA: tilda.with_name(FieldName("nut"))}
        )
        with pytest.raises(ValueError, match="requires the field name nuTilda"):
            _transport(_config(), schemes, solution).correct(
                flow.velocity(), flow.phi(), wrong
            )

    def test_wall_distance_is_required(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        with pytest.raises(ValueError, match="requires the wall distance"):
            _transport(_config(), schemes, solution).correct(
                flow.velocity(), flow.phi(), flow.state(nu_tilda=1e-3)
            )

    def test_wall_distance_needs_one_value_per_cell(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        state = replace(
            flow.state(nu_tilda=1e-3),
            wall_distance=torch.ones(3, dtype=DTYPE),
        )
        with pytest.raises(ValueError, match="wall distance shape"):
            _transport(_config(), schemes, solution).correct(
                flow.velocity(), flow.phi(), state
            )


class TestNumerics:
    @pytest.mark.parametrize("tilda", [2e-3, 1e-2, 5e-2])
    def test_homogeneous_shear_balances_production_and_destruction(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
        tilda: float,
    ) -> None:
        # A uniform field has no transport, so one step is the Newton
        # update of the local production-destruction balance.
        model = _config()
        out = _transport(model, schemes, solution).correct(
            flow.velocity(RATE),
            flow.phi(),
            flow.state(nu_tilda=tilda, distance=DISTANCE, nu=NU),
        )
        torch.testing.assert_close(
            out.transported[NU_TILDA].data,
            _uniform(
                flow.grid.num_cells, _newton_step(model, tilda, ft2=False)
            ),
        )

    def test_wall_cell_converges_without_a_two_step_cycle(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        # At this nuTilda the lagged map nuTilda -> P/D has slope
        # 1 - (-N')/D < -1, so it would oscillate with growing amplitude.
        tilda = 2e-3
        model = _config()
        lagged, newton = _net_slope(model, tilda)
        assert 1.0 - newton / lagged < -1.0
        transport = _transport(model, schemes, solution)
        state = flow.state(nu_tilda=tilda, distance=DISTANCE, nu=NU)
        values = [tilda]
        for _ in range(20):
            state = transport.correct(flow.velocity(RATE), flow.phi(), state)
            values.append(float(state.transported[NU_TILDA].data[0]))
        steps = torch.diff(torch.tensor(values, dtype=DTYPE))
        assert torch.all(steps <= 0.0) or torch.all(steps >= 0.0)
        final = state.transported[NU_TILDA].data
        assert torch.all(_residual(model, final).abs() < 1e-8 * final)

    def test_destruction_weight_scales_the_whole_destruction(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        # The Newton correction lives in the destruction term, so a weight
        # w on that term converges to P = w D nuTilda.
        weight = 2.0
        model = _config()
        context = SolverContext(
            schemes,
            solution,
            {
                (
                    EquationName.MODIFIED_VISCOSITY,
                    destruction_name(NU_TILDA),
                ): torch.tensor(weight, dtype=DTYPE)
            },
        )
        transport = make_turbulence(model, context)
        state = flow.state(nu_tilda=1e-2, distance=DISTANCE, nu=NU)
        for _ in range(40):
            state = transport.correct(flow.velocity(RATE), flow.phi(), state)
        final = state.transported[NU_TILDA].data
        production, destruction = _sources(model, final, ft2=False)
        torch.testing.assert_close(production, weight * destruction * final)

    def test_trip_term_changes_the_balance(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        tilda = 2e-3
        plain = _config()
        tripped = _config(ft2=True)
        out = _transport(tripped, schemes, solution).correct(
            flow.velocity(RATE),
            flow.phi(),
            flow.state(nu_tilda=tilda, distance=DISTANCE, nu=NU),
        )
        torch.testing.assert_close(
            out.transported[NU_TILDA].data,
            _uniform(
                flow.grid.num_cells, _newton_step(tripped, tilda, ft2=True)
            ),
        )
        assert _newton_step(tripped, tilda, ft2=True) != pytest.approx(
            _newton_step(plain, tilda, ft2=False)
        )

    def test_eddy_viscosity_follows_the_new_modified_viscosity(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        model = _config()
        out = _transport(model, schemes, solution).correct(
            flow.velocity(RATE),
            flow.phi(),
            flow.state(nu_tilda=1e-2, distance=DISTANCE, nu=NU),
        )
        assert out.nut is not None
        assert out.nu_eff is not None
        chi3 = (out.transported[NU_TILDA].data / NU) ** 3
        torch.testing.assert_close(
            out.nut.data,
            out.transported[NU_TILDA].data * chi3 / (chi3 + model.Cv1**3),
        )
        torch.testing.assert_close(out.nu_eff.data, out.nut.data + NU)

    def test_one_solve_record_is_returned(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        out = _transport(_config(), schemes, solution).correct(
            flow.velocity(RATE),
            flow.phi(),
            flow.state(nu_tilda=1e-2, distance=DISTANCE),
        )
        assert [record.name for record in out.performances] == ["nuTilda"]
        assert out.performances[0].performance.converged

    def test_irrotational_flow_only_destroys_modified_viscosity(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        # Without rotation the production only survives through fv2 and
        # Cs * Omega = 0; a large nuTilda then decays.
        tilda = 1e-2
        out = _transport(_config(), schemes, solution).correct(
            flow.velocity(0.0),
            flow.phi(),
            flow.state(nu_tilda=tilda, distance=DISTANCE),
        )
        assert torch.all(out.transported[NU_TILDA].data < tilda)
        assert torch.all(out.transported[NU_TILDA].data > 0.0)

    def test_transient_step_mixes_in_the_old_field(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        dt, tilda = 0.05, 1e-2
        model = _config()
        expected = _newton_step(model, tilda, ft2=False, dt=dt)
        state = store_old_time(
            flow.state(nu_tilda=tilda, distance=DISTANCE), dt, schemes
        )
        out = _transport(model, schemes, solution).correct(
            flow.velocity(RATE), flow.phi(), state, dt=dt
        )
        torch.testing.assert_close(
            out.transported[NU_TILDA].data,
            _uniform(flow.grid.num_cells, expected),
        )

    def test_momentum_viscosity_is_built_once(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        model = _transport(_config(), schemes, solution)
        first = model.momentum_viscosity(
            flow.state(nu_tilda=1e-2, distance=DISTANCE),
            flow.velocity(RATE),
            flow.phi(),
        )
        assert first.nu_eff is not None
        assert (
            model.momentum_viscosity(first, flow.velocity(9.0), flow.phi())
            is first
        )

    @pytest.mark.gpu
    def test_step_matches_cuda(
        self,
        flow_on: Callable[[AxisProjectedGrid], ShearFlow],
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        def run(grid: AxisProjectedGrid) -> Tensor:
            flow = flow_on(grid)
            out = _transport(_config(), schemes, solution).correct(
                flow.velocity(RATE),
                flow.phi(),
                flow.state(nu_tilda=1e-2, distance=DISTANCE),
            )
            return out.transported[NU_TILDA].data

        assert_matches_cuda(run, make_grid())
