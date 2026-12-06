"""Algebraic turbulence models: ``nut`` rebuilt without transport."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest
import torch
from pydantic import TypeAdapter
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.equation.context import SolvePass, SolverContext, TimeLevel
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config.property import (
    SmagorinskyTurbulence,
    TurbulenceConfig,
)
from gridfoam.physics.turbulence.factory import make_turbulence

if TYPE_CHECKING:
    from tests.unit.physics.turbulence.conftest import ShearFlow

DTYPE = torch.float64
ADAPTER: TypeAdapter[TurbulenceConfig] = TypeAdapter(TurbulenceConfig)
LAMINAR = ADAPTER.validate_python({"simulationType": "laminar"})
SMAGORINSKY = SmagorinskyTurbulence.model_validate(
    {"simulationType": "LES", "model": "Smagorinsky"}
)


def _smagorinsky_nut(volumes: Tensor, rate: float) -> Tensor:
    """``Ck^1.5 delta^2 rate / sqrt(Ce)`` for ``delta = V^(1/3)``."""
    delta = volumes ** (1.0 / 3.0)
    return SMAGORINSKY.ck**1.5 * delta**2 * rate / math.sqrt(SMAGORINSKY.ce)


class TestNumerics:
    def test_laminar_flow_has_no_eddy_viscosity(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        model = make_turbulence(LAMINAR, SolverContext(schemes, solution))
        state = model.correct(flow.velocity(), flow.phi(), flow.state())
        assert state.nut is not None
        assert state.nu_eff is not None
        torch.testing.assert_close(
            state.nut.data, torch.zeros_like(state.nut.data)
        )
        torch.testing.assert_close(state.nu_eff.data, flow.nu().data)
        assert state.records == ()

    @pytest.mark.parametrize("rate", [1.0, 4.0])
    def test_smagorinsky_correction_sets_nut_and_nu_eff_from_the_shear_rate(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
        rate: float,
    ) -> None:
        model = make_turbulence(SMAGORINSKY, SolverContext(schemes, solution))
        state = model.correct(flow.velocity(rate), flow.phi(), flow.state())
        expected = _smagorinsky_nut(flow.grid.cell_volumes, rate)
        assert state.nut is not None
        assert state.nu_eff is not None
        torch.testing.assert_close(state.nut.data, expected, rtol=1e-9, atol=0)
        torch.testing.assert_close(
            state.nu_eff.data, expected + flow.nu().data, rtol=1e-9, atol=0
        )

    def test_time_step_arguments_do_not_change_nut(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        model = make_turbulence(SMAGORINSKY, SolverContext(schemes, solution))
        velocity, phi, state = flow.velocity(), flow.phi(), flow.state()
        plain = model.correct(velocity, phi, state)
        stepped = model.correct(
            velocity, phi, state, SolvePass(final=True), TimeLevel(0.1)
        )
        assert plain.nut is not None
        assert stepped.nut is not None
        torch.testing.assert_close(stepped.nut.data, plain.nut.data)

    def test_correction_recomputes_a_stored_nut(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        model = make_turbulence(SMAGORINSKY, SolverContext(schemes, solution))
        first = model.correct(flow.velocity(1.0), flow.phi(), flow.state())
        second = model.correct(flow.velocity(2.0), flow.phi(), first)
        assert first.nut is not None
        assert second.nut is not None
        torch.testing.assert_close(second.nut.data, 2.0 * first.nut.data)

    def test_momentum_viscosity_builds_the_viscosity_once(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        model = make_turbulence(SMAGORINSKY, SolverContext(schemes, solution))
        built = model.momentum_viscosity(
            flow.state(), flow.velocity(1.0), flow.phi()
        )
        assert built.nu_eff is not None
        torch.testing.assert_close(
            built.nut.data,  # type: ignore[union-attr]
            _smagorinsky_nut(flow.grid.cell_volumes, 1.0),
            rtol=1e-9,
            atol=0,
        )
        reused = model.momentum_viscosity(built, flow.velocity(5.0), flow.phi())
        assert reused is built

    @pytest.mark.gpu
    def test_smagorinsky_matches_cuda(
        self,
        flow_on: Callable[[AxisProjectedGrid], ShearFlow],
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        def run(grid: AxisProjectedGrid) -> Tensor:
            flow = flow_on(grid)
            model = make_turbulence(
                SMAGORINSKY, SolverContext(schemes, solution)
            )
            state = model.correct(flow.velocity(), flow.phi(), flow.state())
            assert state.nu_eff is not None
            return state.nu_eff.data

        assert_matches_cuda(run, make_grid())
