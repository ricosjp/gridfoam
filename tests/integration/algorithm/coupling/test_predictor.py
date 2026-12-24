"""Momentum predictor, its matrix-only variant and the body force it reads.

The slip channel is uniform at ``U = (1, 0, 0)``, an exact solution of
the steady momentum equation without a pressure gradient. Linear
pressure and temperature fields have exact Gauss gradients on the
uniform grid, so their momentum sources are known in closed form.
"""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

import pytest
import torch
from tests.helpers.fields import exact_patches
from torch import Tensor

from gridfoam.algorithm import CouplingState, StepTime
from gridfoam.algorithm.coupling.energy import BoussinesqBuoyancy
from gridfoam.algorithm.coupling.iteration import make_turbulence_model
from gridfoam.algorithm.coupling.predictor import (
    MomentumAssembler,
    MomentumPredictor,
)
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.equation.context import SolvePass, SolverContext
from gridfoam.meta.config import BoussinesqConfig
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import TEMPERATURE, VELOCITY
from gridfoam.meta.term_names import EquationKey, TermName, buoyancy_name
from gridfoam.physics.flow.momentum import MomentumEquation
from gridfoam.runner.simulation import Simulation
from gridfoam.utils.dimensions import dimTemperature

# Pressure p = G (1 - x), zero at the fixed-value outlet x = 1.
PRESSURE_DROP = 2.0
# Temperature T = TRef + A y; buoyancy is -g beta A y along y.
TEMPERATURE_SLOPE = 3.0
HEAT = BoussinesqConfig(
    beta=0.01, TRef=1.0, Pr=1.0, Prt=1.0, g=(0.0, -9.81, 0.0)
)


def _linear_pressure(state: CouplingState) -> CellField:
    """``p = G (1 - x)`` with the exact value on every patch."""

    def exact(points: Tensor) -> Tensor:
        return PRESSURE_DROP * (1.0 - points[:, 0])

    pressure = state.pressure
    centers = pressure.grid.cell_centers
    return correct_boundary(
        pressure.with_data(exact(centers)).with_boundary_conditions(
            exact_patches(pressure, exact)
        )
    )


def _linear_temperature(state: CouplingState) -> CellField:
    """``T = TRef + A y`` with the exact value on every patch."""

    def exact(points: Tensor) -> Tensor:
        return HEAT.t_ref + TEMPERATURE_SLOPE * points[:, 1]

    grid = state.pressure.grid
    temperature = CellField.zeros(
        grid,
        dimTemperature,
        name=TEMPERATURE,
        boundary_conditions=exact_patches(state.pressure, exact),
    )
    return correct_boundary(temperature.with_data(exact(grid.cell_centers)))


def _exact_buoyancy(grid_centers: Tensor) -> Tensor:
    """``-gh grad(rhok)`` with ``gh = g.x`` and ``rhok = 1 - beta (T - TRef)``.

    Only the ``y`` component is non-zero: ``g_y beta A y``.
    """
    force = torch.zeros_like(grid_centers)
    force[:, 1] = HEAT.g[1] * HEAT.beta * TEMPERATURE_SLOPE * grid_centers[:, 1]
    return force


@pytest.fixture
def context(case: Simulation) -> SolverContext:
    """Case schemes and solvers; ``U`` is relaxed with ``0.7``."""
    return SolverContext(case.scheme, case.solution)


@pytest.fixture
def viscous_state(
    case: Simulation, context: SolverContext, state: CouplingState
) -> CouplingState:
    """Uniform flow after the turbulence model has set ``nuEff``."""
    model = make_turbulence_model(
        context, case.config.simulator.flow_properties.turbulence
    )
    assert model is not None and state.turbulence_state is not None
    turbulence_state = model.momentum_viscosity(
        state.turbulence_state, state.velocity, state.phi
    )
    assert turbulence_state.nu_eff is not None
    return replace(
        state, nu_eff=turbulence_state.nu_eff, turbulence_state=turbulence_state
    )


class TestNumerics:
    """Predictor solve, relaxation, matrix-only mode and body forces."""

    @pytest.mark.parametrize("predict", [False, True])
    def test_one_boundary_evaluation_before_assembly(
        self,
        context: SolverContext,
        viscous_state: CouplingState,
        monkeypatch: pytest.MonkeyPatch,
        predict: bool,
    ) -> None:
        correct = MomentumEquation.correct
        seen: list[CellField] = []

        def counting(equation: MomentumEquation, field: CellField) -> CellField:
            corrected = correct(equation, field)
            seen.append(corrected)
            return corrected

        monkeypatch.setattr(MomentumEquation, "correct", counting)
        stage = (
            MomentumPredictor(context)
            if predict
            else MomentumAssembler(context)
        )
        result = stage.predict(viscous_state, StepTime.steady(), SolvePass())
        # Only the predictor also corrects the solved velocity.
        assert len(seen) == (2 if predict else 1)
        assert result.velocity is seen[-1]

    def test_uniform_slip_flow_is_a_fixed_point_of_the_predictor(
        self, context: SolverContext, viscous_state: CouplingState
    ) -> None:
        """With ``p = 0`` the uniform flow solves its own momentum equation.

        The solve starts from a zero residual, so the velocity is
        returned to round-off; ``1e-12`` is far below the ``1e-8``
        PBiCGStab tolerance.
        """
        prediction = MomentumPredictor(context).predict(
            viscous_state, StepTime.steady(), SolvePass()
        )
        expected = torch.zeros_like(prediction.velocity.data)
        expected[:, 0] = 1.0
        torch.testing.assert_close(
            prediction.velocity.data, expected, rtol=0.0, atol=1e-12
        )
        assert [record.name for record in prediction.records] == [VELOCITY]

    def test_returned_matrix_omits_pressure_gradient_and_buoyancy(
        self, context: SolverContext, viscous_state: CouplingState
    ) -> None:
        """``b - A U`` of the returned matrix is ``V (grad p - B)``.

        The predictor solves ``A U = b - V grad p + V B`` but returns
        ``A`` and ``b`` alone, which the pressure equation reads as ``A``
        and ``H``. For the linear fields ``grad p = (-G, 0, 0)`` and
        ``B = (0, g_y beta A y, 0)`` exactly. The forces are of order
        ``1e-2``; PBiCGStab stops at a normalized residual of ``1e-8``
        (measured gap ``1e-10``), so ``1e-8`` bounds the solve error.
        """
        pressure = _linear_pressure(viscous_state)
        temperature = _linear_temperature(viscous_state)
        state = replace(viscous_state, pressure=pressure).with_fields(
            {TEMPERATURE: temperature}
        )
        prediction = MomentumPredictor(
            context, body_forces=(BoussinesqBuoyancy(context, HEAT),)
        ).predict(state, StepTime.steady(), SolvePass())
        grid = state.velocity.grid
        volume = grid.cell_volumes.unsqueeze(-1)
        gradient = torch.zeros_like(grid.cell_centers)
        gradient[:, 0] = -PRESSURE_DROP
        expected = volume * (gradient - _exact_buoyancy(grid.cell_centers))
        residual = prediction.matrix.residual(prediction.velocity.data)
        torch.testing.assert_close(residual, expected, rtol=0.0, atol=1e-8)

    def test_body_forces_add_up(
        self, context: SolverContext, viscous_state: CouplingState
    ) -> None:
        """Two equal forces act as one of twice the size.

        Without a pressure gradient the solved velocity leaves the residual
        ``-V sum(f)`` of the returned matrix, so two copies of the exact
        buoyancy give twice its residual (solve tolerance as above).
        """
        temperature = _linear_temperature(viscous_state)
        state = viscous_state.with_fields({TEMPERATURE: temperature})
        force = BoussinesqBuoyancy(context, HEAT)
        prediction = MomentumPredictor(
            context, body_forces=(force, force)
        ).predict(state, StepTime.steady(), SolvePass())
        grid = state.velocity.grid
        volume = grid.cell_volumes.unsqueeze(-1)
        expected = -2.0 * volume * _exact_buoyancy(grid.cell_centers)
        residual = prediction.matrix.residual(prediction.velocity.data)
        torch.testing.assert_close(residual, expected, rtol=0.0, atol=1e-8)

    def test_relaxation_keeps_the_residual_and_raises_the_diagonal(
        self,
        context: SolverContext,
        viscous_state: CouplingState,
    ) -> None:
        """``U`` relaxed by ``0.7`` adds the same ``(D' - D) U`` to both sides.

        The ``Final`` pass has no ``UFinal`` entry and stays unrelaxed.
        A perturbed velocity gives a non-zero residual, which relaxation
        must not change; the diagonal grows by at least ``1 / 0.7``
        because dominance is enforced before the division.
        """
        velocity = viscous_state.velocity
        x = velocity.grid.cell_centers
        bump = 0.3 * torch.sin(3.0 * x[:, 0]) * torch.cos(2.0 * x[:, 1])
        perturbed = correct_boundary(
            velocity.with_data(
                velocity.data
                + torch.stack([bump, 0.5 * bump, torch.zeros_like(bump)], 1)
            )
        )
        state = replace(viscous_state, velocity=perturbed)
        assembler = MomentumAssembler(context)
        relaxed = assembler.predict(state, StepTime.steady(), SolvePass())
        plain = assembler.predict(
            state, StepTime.steady(), SolvePass(final=True)
        )
        unrelaxed_residual = plain.matrix.residual(plain.velocity.data)
        assert unrelaxed_residual.abs().max() > 1e-3
        torch.testing.assert_close(
            relaxed.matrix.residual(relaxed.velocity.data),
            unrelaxed_residual,
            rtol=0.0,
            atol=1e-14,
        )
        assert bool(
            (relaxed.matrix.diag >= plain.matrix.diag / 0.7 - 1e-14).all()
        )

    def test_momentum_predictor_off_assembles_the_same_matrix_unsolved(
        self, context: SolverContext, viscous_state: CouplingState
    ) -> None:
        """``momentumPredictor no`` keeps ``U`` and records no solve.

        The pressure equation must still see the matrix the predictor
        would have returned, so both share ``assemble_momentum``.
        """
        pressure = _linear_pressure(viscous_state)
        state = replace(viscous_state, pressure=pressure)
        time, solve_pass = StepTime.steady(), SolvePass()
        assembled = MomentumAssembler(context).predict(state, time, solve_pass)
        predicted = MomentumPredictor(context).predict(state, time, solve_pass)
        assert assembled.records == ()
        torch.testing.assert_close(
            assembled.velocity.data, state.velocity.data, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(assembled.matrix.diag, predicted.matrix.diag)
        torch.testing.assert_close(
            assembled.matrix.source, predicted.matrix.source
        )

    @pytest.mark.parametrize("weight", [None, 0.5], ids=["unweighted", "half"])
    def test_buoyancy_is_minus_gh_grad_rhok_times_its_weight(
        self,
        case: Simulation,
        viscous_state: CouplingState,
        weight: float | None,
    ) -> None:
        """A linear ``T`` gives the exact force; a term weight scales it."""
        operators: dict[tuple[EquationKey, TermName], Tensor] = {}
        if weight is not None:
            key = (EquationName.MOMENTUM, buoyancy_name())
            operators[key] = torch.tensor(weight, dtype=torch.float64)
        context = SolverContext(
            case.scheme, case.solution, MappingProxyType(operators)
        )
        temperature = _linear_temperature(viscous_state)
        force = BoussinesqBuoyancy(context, HEAT).momentum_source(
            viscous_state.with_fields({TEMPERATURE: temperature})
        )
        assert force is not None
        scale = 1.0 if weight is None else weight
        expected = scale * _exact_buoyancy(temperature.grid.cell_centers)
        torch.testing.assert_close(force, expected, rtol=0.0, atol=1e-14)

    def test_buoyancy_is_absent_without_temperature(
        self, context: SolverContext, viscous_state: CouplingState
    ) -> None:
        buoyancy = BoussinesqBuoyancy(context, HEAT)
        assert TEMPERATURE not in viscous_state.fields
        assert buoyancy.momentum_source(viscous_state) is None

    def test_laminar_viscosity_sets_nu_eff_to_nu(
        self, state: CouplingState, viscous_state: CouplingState
    ) -> None:
        """The laminar model adds no eddy viscosity: ``nuEff = nu``."""
        assert viscous_state.turbulence_state is not None
        assert viscous_state.turbulence_state.nu_eff is viscous_state.nu_eff
        torch.testing.assert_close(viscous_state.nu_eff.data, state.nu_eff.data)
