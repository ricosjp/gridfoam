"""Pressure corrector: options per driver and continuity on a slip channel."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from gridfoam.algorithm import CouplingState, StepTime
from gridfoam.algorithm.coupling.corrector import (
    Consistency,
    PressureCorrector,
    PressureOptions,
)
from gridfoam.algorithm.coupling.iteration import (
    CouplingIteration,
    coupling_iteration,
    make_turbulence_model,
)
from gridfoam.boundary.conditions.basic import EmptyBC, ZeroGradientBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.equation.context import SolverContext
from gridfoam.fv.operators.div import gauss_div
from gridfoam.fv.operators.flux import flux
from gridfoam.meta.config import FvSolutionConfig, SIMPLEAlgorithm
from gridfoam.meta.field_names import PHI, PRESSURE, VELOCITY
from gridfoam.runner.simulation import Simulation

_SOLVERS = {"p": {"solver": "PCG", "preconditioner": "DIC", "tolerance": 1e-8}}


def _algorithms(entries: dict[str, object]) -> FvSolutionConfig:
    return FvSolutionConfig.model_validate({"solvers": _SOLVERS, **entries})


def _iteration(
    case: Simulation, algorithm: SIMPLEAlgorithm
) -> CouplingIteration:
    corrector = PressureCorrector(
        SolverContext(case.scheme, case.solution),
        algorithm,
        PressureOptions(relax_pressure=False),
    )
    context = SolverContext(case.scheme, case.solution)
    turbulence = make_turbulence_model(
        context, case.config.simulator.flow_properties.turbulence
    )
    return coupling_iteration(
        context,
        corrector,
        momentum_predictor=True,
        turbulence=turbulence,
    )


def _non_solenoidal_state(case: Simulation) -> CouplingState:
    """Smoothly perturbed velocity whose flux has a large divergence."""
    assert case.state.turbulence_state is not None
    velocity = case.fields[VELOCITY]
    x = velocity.grid.cell_centers
    bump = 0.3 * torch.sin(3.0 * x[:, 0]) * torch.cos(2.0 * x[:, 1])
    data = velocity.data + torch.stack(
        [bump, 0.5 * bump, torch.zeros_like(bump)], dim=1
    )
    velocity = correct_boundary(velocity.with_data(data))
    nu = case.molecular_viscosity(case.fields, case.state.turbulence_state.nu)
    return CouplingState(
        velocity,
        case.fields[PRESSURE],
        flux(velocity).with_name(PHI),
        nu,
        turbulence_state=replace(
            case.state.turbulence_state, nu=nu, nu_eff=None
        ),
    )


def _closed_pressure(state: CouplingState) -> CouplingState:
    """Pressure with no fixed-value patch, which needs a reference cell."""
    boundary = state.pressure.boundary
    assert boundary is not None
    patches = {
        patch: (
            condition if isinstance(condition, EmptyBC) else ZeroGradientBC()
        )
        for patch, condition in boundary.patches.items()
    }
    pressure = correct_boundary(
        state.pressure.with_boundary_conditions(patches)
    )
    return replace(state, pressure=pressure)


class TestNumerics:
    """Continuity on the predicted flux and the options each driver uses."""

    def test_correction_reduces_divergence(self, case: Simulation) -> None:
        """``div(phi)`` drops from order one to the PCG tolerance.

        The input flux is ``flux(U)`` of a perturbed velocity. The
        corrected flux is ``phiHbyA - flux(p)`` from a pressure equation
        solved to ``1e-8``, so continuity holds to about that level.
        """
        algorithm = case.config.simulator.fv_solution.SIMPLE
        assert algorithm is not None
        state = _non_solenoidal_state(case)
        before = gauss_div(state.phi.grid, state.phi).abs().max()
        result = _iteration(case, algorithm).run(state, StepTime.steady())
        after = gauss_div(result.state.phi.grid, result.state.phi).abs().max()
        assert torch.isfinite(after)
        assert before > 1e-2
        assert after < 1e-6

    def test_reference_cell_pins_closed_pressure(
        self, case: Simulation
    ) -> None:
        """A reference cell keeps an all-Neumann pressure solvable."""
        algorithm = SIMPLEAlgorithm(pRefCell=0, pRefValue=0.0)
        state = _closed_pressure(_non_solenoidal_state(case))
        result = _iteration(case, algorithm).run(state, StepTime.steady())
        assert torch.isfinite(result.state.pressure.data).all()
        divergence = gauss_div(result.state.phi.grid, result.state.phi)
        assert divergence.abs().max() < 1e-6

    def test_fixed_value_outlet_needs_no_reference(
        self, case: Simulation
    ) -> None:
        """A fixed-value outlet already sets the level, so no pin is read.

        ``SIMPLEAlgorithm()`` has no ``pRefCell``; a closed pressure with
        the same settings is rejected in ``TestErrorHandling``.
        """
        state = _non_solenoidal_state(case)
        result = _iteration(case, SIMPLEAlgorithm()).run(
            state, StepTime.steady()
        )
        assert torch.isfinite(result.state.pressure.data).all()
        divergence = gauss_div(result.state.phi.grid, result.state.phi)
        assert divergence.abs().max() < 1e-6

    def test_simple_relaxes_one_corrector_without_ddt_corr(self) -> None:
        config = _algorithms({"SIMPLE": {"consistent": True}}).SIMPLE
        assert config is not None
        assert PressureOptions.for_simple(config) == PressureOptions(
            n_correctors=1,
            relax_pressure=True,
            ddt_corr=False,
            consistency=Consistency.SIMPLEC,
            always_final=False,
        )

    def test_piso_is_unrelaxed_and_always_final(self) -> None:
        config = _algorithms({"PISO": {"nCorrectors": 3}}).PISO
        assert config is not None
        assert PressureOptions.for_piso(config) == PressureOptions(
            n_correctors=3,
            relax_pressure=False,
            ddt_corr=True,
            consistency=Consistency.NONE,
            always_final=True,
        )

    def test_pimple_floors_simplec_and_follows_ddt_corr(self) -> None:
        config = _algorithms(
            {"PIMPLE": {"nCorrectors": 2, "ddtCorr": False, "consistent": True}}
        ).PIMPLE
        assert config is not None
        assert PressureOptions.for_pimple(config) == PressureOptions(
            n_correctors=2,
            relax_pressure=True,
            ddt_corr=False,
            consistency=Consistency.FLOORED_SIMPLEC,
            always_final=False,
        )

    def test_pimple_without_consistent_uses_rau(self) -> None:
        config = _algorithms({"PIMPLE": {"consistent": False}}).PIMPLE
        assert config is not None
        options = PressureOptions.for_pimple(config)
        assert options.consistency is Consistency.NONE


class TestErrorHandling:
    """A closed pressure needs a complete, on-grid reference cell."""

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            pytest.param({}, "set pRefCell and pRefValue", id="missing"),
            pytest.param(
                {"pRefCell": 0}, "set together", id="cell-without-value"
            ),
            pytest.param(
                {"pRefValue": 0.0}, "set together", id="value-without-cell"
            ),
            pytest.param(
                {"pRefCell": 10**6, "pRefValue": 0.0},
                "outside the grid",
                id="cell-off-grid",
            ),
        ],
    )
    def test_incomplete_or_off_grid_reference_is_rejected(
        self,
        case: Simulation,
        options: dict[str, float],
        message: str,
    ) -> None:
        algorithm = SIMPLEAlgorithm.model_validate(options)
        state = _closed_pressure(_non_solenoidal_state(case))
        with pytest.raises(ValueError, match=message):
            _iteration(case, algorithm).run(state, StepTime.steady())
