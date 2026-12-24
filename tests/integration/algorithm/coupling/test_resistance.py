"""Implicit momentum resistance on uniform and locally refined channels."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from tests.helpers.grids import make_grid, refined_grid
from torch import Tensor

from gridfoam.algorithm import CouplingState, StepTime
from gridfoam.algorithm.coupling.corrector import (
    PressureCorrector,
    PressureOptions,
)
from gridfoam.algorithm.coupling.iteration import coupling_iteration
from gridfoam.algorithm.coupling.predictor import (
    MomentumAssembler,
    MomentumPredictor,
)
from gridfoam.boundary.correct import correct_boundary, zero_gradient_field
from gridfoam.core.fields import CellField
from gridfoam.equation.context import SolvePass, SolverContext
from gridfoam.fv.operators.div import gauss_div
from gridfoam.fv.operators.flux import flux
from gridfoam.meta.field_names import NU_EFF, PHI, PRESSURE, VELOCITY
from gridfoam.runner.fields import create_fields
from gridfoam.runner.simulation import Simulation
from gridfoam.utils.dimensions import dimless, dimTime

_RATE = dimless / dimTime


def _refined_state(case: Simulation) -> CouplingState:
    grid = refined_grid()
    fields = create_fields(grid, case.config.simulator.conditions)
    velocity = correct_boundary(fields[VELOCITY])
    nu = case.molecular_viscosity(fields, None)
    return CouplingState(
        velocity,
        correct_boundary(fields[PRESSURE]),
        flux(velocity).with_name(PHI),
        zero_gradient_field(grid, nu.data, nu.dimension, name=NU_EFF),
    )


class TestNumerics:
    @pytest.mark.parametrize("predict", [True, False])
    def test_integrated_diagonal_before_relaxation(
        self, case: Simulation, predict: bool
    ) -> None:
        state = _refined_state(case)
        grid = state.velocity.grid
        assert grid.cell_volumes.max() > grid.cell_volumes.min()
        context = SolverContext(case.scheme, case.solution)
        stage = (
            MomentumPredictor(context)
            if predict
            else MomentumAssembler(context)
        )
        time = StepTime.steady()
        # UFinal has no relaxation entry in this case.
        plain = SolvePass(final=True)
        base = stage.predict(state, time, plain).matrix
        alpha = CellField(grid, 2 * grid.cell_centers[:, 1], _RATE)
        damped = replace(state, momentum_resistance=alpha)
        matrix = stage.predict(damped, time, plain).matrix
        torch.testing.assert_close(
            matrix.diag - base.diag, grid.cell_volumes * alpha.data
        )
        torch.testing.assert_close(matrix.lower, base.lower)
        torch.testing.assert_close(matrix.upper, base.upper)
        torch.testing.assert_close(matrix.source, base.source)

        expected = matrix.relaxed(0.7, state.velocity.data)
        actual = stage.predict(damped, time, SolvePass()).matrix
        torch.testing.assert_close(actual.diag, expected.diag)
        torch.testing.assert_close(actual.source, expected.source)

    @pytest.mark.parametrize("predict", [True, False])
    def test_pressure_projection_and_sensitivity(
        self, case: Simulation, state: CouplingState, predict: bool
    ) -> None:
        context = SolverContext(case.scheme, case.solution)
        algorithm = case.config.simulator.fv_solution.SIMPLE
        assert algorithm is not None
        corrector = PressureCorrector(context, algorithm, PressureOptions())
        iteration = coupling_iteration(
            context, corrector, momentum_predictor=predict
        )
        grid = state.velocity.grid
        time = StepTime.steady()

        def solve(data: Tensor) -> CouplingState:
            alpha = CellField(grid, data, _RATE)
            damped = replace(state, momentum_resistance=alpha)
            result = iteration.run(damped, time).state
            assert result.momentum_resistance is alpha
            assert gauss_div(grid, result.phi).abs().max() < 1e-6
            return result

        nu = state.nu_eff
        state = replace(
            state,
            nu_eff=zero_gradient_field(
                grid, nu.data, nu.dimension, name=NU_EFF
            ),
        )
        reference = iteration.run(state, time).state
        zero = solve(torch.zeros_like(grid.cell_volumes))
        alpha = (3 * grid.cell_centers[:, 1]).requires_grad_()
        damped = solve(alpha)
        for original, unchanged, changed in (
            (reference.velocity.data, zero.velocity.data, damped.velocity.data),
            (reference.pressure.data, zero.pressure.data, damped.pressure.data),
            (reference.phi.pack(), zero.phi.pack(), damped.phi.pack()),
        ):
            torch.testing.assert_close(original, unchanged)
            assert (changed - original).abs().max() > 1e-5

        # Differentiate the projected pressure with respect to the drag profile.
        (gradient,) = torch.autograd.grad(damped.pressure.data.mean(), alpha)
        direction = grid.cell_centers[:, 0]
        delta = 1e-4
        plus = solve(alpha.detach() + delta * direction)
        minus = solve(alpha.detach() - delta * direction)
        difference = (plus.pressure.data - minus.pressure.data).mean() / (
            2 * delta
        )
        assert difference.abs() > 1e-4
        torch.testing.assert_close(
            gradient @ direction, difference, rtol=1e-4, atol=1e-7
        )


class TestErrorHandling:
    def test_invalid_coefficients(
        self, case: Simulation, state: CouplingState
    ) -> None:
        grid = state.velocity.grid
        stage = MomentumAssembler(SolverContext(case.scheme, case.solution))
        for alpha in (
            CellField.uniform(make_grid(), 1.0, _RATE),
            CellField.uniform(grid, (1.0, 1.0), _RATE),
            CellField.uniform(grid, 1.0, dimless),
            CellField(grid, grid.cell_volumes.float(), _RATE),
            CellField.uniform(grid, -1.0, _RATE),
            CellField.uniform(grid, float("inf"), _RATE),
            CellField.uniform(grid, float("nan"), _RATE),
        ):
            with pytest.raises(ValueError, match="momentum_resistance"):
                stage.predict(
                    replace(state, momentum_resistance=alpha),
                    StepTime.steady(),
                    SolvePass(),
                )
