"""PISO on a slip channel: one Euler step and CPU/CUDA agreement."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from gridfoam.algorithm import Piso
from gridfoam.fv.operators.div import gauss_div
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import PRESSURE
from gridfoam.physics.turbulence.interfaces import ITurbulenceModel
from gridfoam.runner.runner import Runner
from gridfoam.runner.state import RunState

type CaseFactory = Callable[..., GridfoamConfig]
type StepRunner = Callable[[GridfoamConfig], list[RunState]]

DELTA_T = 0.1


class TestNumerics:
    """One implicit Euler step with ``nCorrectors`` pressure solves."""

    @pytest.mark.parametrize("n_correctors", [1, 2])
    def test_one_step_runs_one_pressure_solve_per_corrector(
        self,
        flow_case: CaseFactory,
        perturbed_steps: StepRunner,
        n_correctors: int,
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
        steps = perturbed_steps(config)
        assert len(steps) == 1
        state = steps[0]
        assert state.index == 1
        assert state.time == pytest.approx(DELTA_T)
        assert state.converged is False
        pressure_solves = [
            record for record in state.records if record.name == PRESSURE
        ]
        assert len(pressure_solves) == n_correctors

    def test_final_flux_is_divergence_free(
        self, flow_case: CaseFactory, perturbed_steps: StepRunner
    ) -> None:
        """Velocity and pressure are finite and the final flux is solenoidal.

        The last pressure corrector enforces ``div(phi) = 0`` up to the
        ``1e-8`` PCG tolerance, even from a start that is not solenoidal.
        """
        config = flow_case(algorithm="PISO", end_time=DELTA_T, delta_t=DELTA_T)
        state = perturbed_steps(config)[-1]
        assert torch.isfinite(state.velocity.data).all()
        assert torch.isfinite(state.pressure.data).all()
        divergence = gauss_div(state.phi.grid, state.phi)
        assert divergence.abs().max() < 1e-6

    def test_uniform_flow_is_preserved_exactly(
        self, flow_case: CaseFactory
    ) -> None:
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

    def test_with_turbulence_keeps_the_driver_and_its_settings(
        self, flow_case: CaseFactory, turbulence_model: ITurbulenceModel
    ) -> None:
        """The iteration swap is checked in ``coupling/test_iteration.py``."""
        config = flow_case(algorithm="PISO", end_time=DELTA_T, delta_t=DELTA_T)
        configured = Runner.from_config(config).prepare().algorithm
        assert isinstance(configured, Piso)
        swapped = configured.with_turbulence(turbulence_model)
        assert isinstance(swapped, Piso)
        assert swapped.iteration.turbulence is turbulence_model
        assert swapped.archive is configured.archive


@pytest.mark.gpu
def test_cuda_matches_cpu(
    flow_case: CaseFactory, perturbed_steps: StepRunner
) -> None:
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
        final[device] = perturbed_steps(config)[-1]
    for name in ("velocity", "pressure"):
        torch.testing.assert_close(
            getattr(final["cuda"], name).data.cpu(),
            getattr(final["cpu"], name).data,
            rtol=1e-8,
            atol=1e-8,
        )
