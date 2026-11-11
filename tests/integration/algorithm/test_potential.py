"""Potential flow on a slip channel."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from gridfoam.algorithm import PotentialFlowSolver, potential_flow
from gridfoam.fv.operators.div import gauss_div
from gridfoam.meta.config import GridfoamConfig, PotentialFlowConfig
from gridfoam.meta.field_names import PRESSURE, VELOCITY
from gridfoam.runner.runner import Runner
from gridfoam.runner.simulation import Simulation

type CaseFactory = Callable[..., GridfoamConfig]


@pytest.fixture
def case(flow_case: CaseFactory) -> Simulation:
    """Prepared slip channel with uniform inflow and a fixed outlet ``p``."""
    return Runner.from_config(flow_case()).prepare()


class TestNumerics:
    """The potential solve returns the uniform flow of a straight channel."""

    def test_flux_is_divergence_free(self, case: Simulation) -> None:
        """``div(phi)`` vanishes to the solver tolerance in every cell."""
        result = potential_flow(
            case.fields[VELOCITY],
            case.scheme,
            case.solution.solver(PRESSURE),
            PotentialFlowConfig(),
            pressure=case.fields[PRESSURE],
        )
        divergence = gauss_div(result.phi.grid, result.phi)
        assert torch.isfinite(result.phi.single).all()
        assert torch.isfinite(divergence).all()
        assert divergence.abs().max() < 1e-8
        assert float(result.continuity_error) < 1e-8
        assert float(result.velocity_error) < 1e-8

    def test_velocity_is_uniform_inflow(self, case: Simulation) -> None:
        """Slip walls leave the irrotational solution at ``U = (1, 0, 0)``.

        The internal velocity is zeroed before the solve, so recovering the
        inflow everywhere shows that ``Phi`` was solved and reconstructed
        from its gradient.
        """
        solver = PotentialFlowSolver(
            case.scheme,
            case.solution.solver(PRESSURE),
            PotentialFlowConfig(),
        )
        result = solver.initialize(
            case.fields[VELOCITY], pressure=case.fields[PRESSURE]
        )
        expected = torch.zeros_like(result.velocity.data)
        expected[:, 0] = 1.0
        torch.testing.assert_close(
            result.velocity.data, expected, rtol=0.0, atol=1e-7
        )
        assert torch.isfinite(result.potential.data).all()
        assert len(result.performances) >= 1


class TestErrorHandling:
    """Inputs that the potential solver rejects."""

    def test_scalar_velocity_is_rejected(self, case: Simulation) -> None:
        with pytest.raises(ValueError, match="component shape"):
            potential_flow(
                case.fields[PRESSURE],
                case.scheme,
                case.solution.solver(PRESSURE),
                PotentialFlowConfig(),
            )
