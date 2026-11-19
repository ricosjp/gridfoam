"""Spalart-Allmaras modified-viscosity transport."""

from __future__ import annotations

import math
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
from gridfoam.meta.field_names import NU_TILDA, FieldName
from gridfoam.physics.turbulence.state import store_old_time
from gridfoam.physics.turbulence.transport.factory import make_turbulence
from gridfoam.physics.turbulence.transport.interfaces import ITurbulenceModel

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
    model: SpalartAllmarasTurbulence, tilda: float, stilda: float
) -> float:
    """``fw`` of the Spalart-Allmaras paper for a uniform wall distance."""
    r = min(tilda / (stilda * (model.kappa * DISTANCE) ** 2), 10.0)
    g = r + model.Cw2 * (r**6 - r)
    cw3 = model.Cw3**6
    return g * ((1.0 + cw3) / (g**6 + cw3)) ** (1.0 / 6.0)


def _equilibrium(
    model: SpalartAllmarasTurbulence, tilda: float, *, ft2: bool
) -> float:
    """Steady uniform ``nuTilda`` for the production-destruction balance."""
    chi = tilda / NU
    fv1 = chi**3 / (chi**3 + model.Cv1**3)
    fv2 = 1.0 - chi / (1.0 + chi * fv1)
    stilda = max(
        RATE + fv2 * tilda / (model.kappa * DISTANCE) ** 2, model.Cs * RATE
    )
    cw1 = model.Cb1 / model.kappa**2 + (1.0 + model.Cb2) / model.sigma_nut
    fw = _wall_destruction(model, tilda, stilda)
    ft2_value = model.Ct3 * math.exp(-model.Ct4 * chi**2) if ft2 else 0.0
    production = model.Cb1 * stilda * (1.0 - ft2_value)
    destruction = (cw1 * fw - model.Cb1 / model.kappa**2 * ft2_value) / (
        DISTANCE**2
    )
    return production / destruction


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
        # The destruction coefficient uses the old nuTilda, so the new
        # value is production / (destruction / nuTilda_old * nuTilda_old).
        model = _config()
        out = _transport(model, schemes, solution).correct(
            flow.velocity(RATE),
            flow.phi(),
            flow.state(nu_tilda=tilda, distance=DISTANCE, nu=NU),
        )
        torch.testing.assert_close(
            out.transported[NU_TILDA].data,
            _uniform(
                flow.grid.num_cells, _equilibrium(model, tilda, ft2=False)
            ),
        )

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
                flow.grid.num_cells, _equilibrium(tripped, tilda, ft2=True)
            ),
        )
        assert _equilibrium(tripped, tilda, ft2=True) != pytest.approx(
            _equilibrium(plain, tilda, ft2=False)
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
        # (new - old)/dt + c new = s, with c = s / steady from the balance.
        dt, tilda = 0.05, 1e-2
        model = _config()
        steady = _equilibrium(model, tilda, ft2=False)
        chi = tilda / NU
        fv1 = chi**3 / (chi**3 + model.Cv1**3)
        fv2 = 1.0 - chi / (1.0 + chi * fv1)
        stilda = max(
            RATE + fv2 * tilda / (model.kappa * DISTANCE) ** 2,
            model.Cs * RATE,
        )
        source = model.Cb1 * stilda * tilda
        sink = source / steady
        expected = (tilda / dt + source) / (1.0 / dt + sink)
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
