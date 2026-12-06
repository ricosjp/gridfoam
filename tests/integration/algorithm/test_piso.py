"""PISO on a slip channel: one Euler step and CPU/CUDA agreement."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from gridfoam.boundary.correct import correct_boundary
from gridfoam.fv.operators.div import gauss_div
from gridfoam.fv.operators.flux import flux
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import PHI, PRESSURE, VELOCITY
from gridfoam.runner.runner import Runner
from gridfoam.runner.simulation import Simulation
from gridfoam.runner.state import RunState

type CaseFactory = Callable[..., GridfoamConfig]

DELTA_T = 0.1


def _perturb(case: Simulation) -> None:
    """Replace the uniform start by a smooth, non-solenoidal velocity."""
    velocity = case.fields[VELOCITY]
    x = velocity.grid.cell_centers
    bump = 0.3 * torch.sin(3.0 * x[:, 0]) * torch.cos(2.0 * x[:, 1])
    data = velocity.data + torch.stack(
        [bump, 0.5 * bump, torch.zeros_like(bump)], dim=1
    )
    perturbed = correct_boundary(velocity.with_data(data))
    case.state = case.state.with_fields({VELOCITY: perturbed}).with_fluxes(
        {PHI: flux(perturbed).with_name(PHI)}
    )


def _perturbed_run(config: GridfoamConfig) -> list[RunState]:
    runner = Runner.from_config(config)
    case = runner.prepare()
    _perturb(case)
    return list(runner.iterate(case))


class TestNumerics:
    """One implicit Euler step with ``nCorrectors`` pressure solves."""

    @pytest.mark.parametrize("n_correctors", [1, 2])
    def test_single_step(
        self, flow_case: CaseFactory, n_correctors: int
    ) -> None:
        """The step ends at ``endTime`` with one pressure solve per corrector.

        PISO never reports convergence: it has no residual control, so the
        time loop alone decides when the run ends.
        """
        config = flow_case(
            algorithm="PISO",
            end_time=DELTA_T,
            delta_t=DELTA_T,
            n_correctors=n_correctors,
        )
        steps = _perturbed_run(config)
        assert len(steps) == 1
        state = steps[0]
        assert state.index == 1
        assert state.time == pytest.approx(DELTA_T)
        assert state.converged is False
        pressure_solves = [
            record for record in state.records if record.name == PRESSURE
        ]
        assert len(pressure_solves) == n_correctors

    def test_velocity_stays_finite(self, flow_case: CaseFactory) -> None:
        """Velocity and pressure are finite and the final flux is solenoidal.

        The last pressure corrector enforces ``div(phi) = 0`` up to the
        ``1e-8`` PCG tolerance, even from a start that is not solenoidal.
        """
        config = flow_case(algorithm="PISO", end_time=DELTA_T, delta_t=DELTA_T)
        state = _perturbed_run(config)[-1]
        assert torch.isfinite(state.velocity.data).all()
        assert torch.isfinite(state.pressure.data).all()
        divergence = gauss_div(state.phi.grid, state.phi)
        assert divergence.abs().max() < 1e-6

    def test_uniform_flow_is_preserved(self, flow_case: CaseFactory) -> None:
        """Uniform inflow through a slip channel is an exact solution.

        With ``U = (1, 0, 0)`` and ``p = 0`` the momentum residual and the
        pressure source vanish, so one step must leave both unchanged.
        """
        config = flow_case(algorithm="PISO", end_time=DELTA_T, delta_t=DELTA_T)
        state = Runner.from_config(config).run()
        expected = torch.zeros_like(state.velocity.data)
        expected[:, 0] = 1.0
        torch.testing.assert_close(
            state.velocity.data, expected, rtol=0.0, atol=1e-10
        )
        torch.testing.assert_close(
            state.pressure.data,
            torch.zeros_like(state.pressure.data),
            rtol=0.0,
            atol=1e-10,
        )


@pytest.mark.gpu
def test_cuda_matches_cpu(flow_case: CaseFactory) -> None:
    """Final ``U`` and ``p`` on CUDA agree with the CPU run.

    The linear solves are iterative (PCG and PBiCGStab, stopped at
    ``1e-8``), so reductions in a different order change the iterates by
    round-off that the solver tolerance does not amplify. ``1e-8`` bounds
    that difference for float64 fields of order one. Both runs share the
    output directory; ``overwrite_file`` is true.
    """
    final = {}
    for device in ("cpu", "cuda"):
        config = flow_case(
            algorithm="PISO",
            end_time=2 * DELTA_T,
            delta_t=DELTA_T,
            device=device,
        )
        final[device] = _perturbed_run(config)[-1]
    for name in ("velocity", "pressure"):
        torch.testing.assert_close(
            getattr(final["cuda"], name).data.cpu(),
            getattr(final["cpu"], name).data,
            rtol=1e-8,
            atol=1e-8,
        )
