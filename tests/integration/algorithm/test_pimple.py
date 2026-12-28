"""PIMPLE on a slip channel: outer correctors and CPU/CUDA agreement."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tests.helpers.cases import build_flow_case, run_perturbed
from tests.helpers.devices import assert_case_matches_cuda
from tests.helpers.turbulence import StubTurbulence
from torch import Tensor

from gridfoam.algorithm import Pimple
from gridfoam.fv.operators.div import gauss_div
from gridfoam.runner.runner import Runner

DELTA_T = 0.1
N_OUTER = 3
# Linear solves per outer corrector: one for U and one for p.
SOLVES_PER_OUTER = 2


class TestNumerics:
    """``residualControl`` shortens the outer loop, not the time loop."""

    @pytest.mark.parametrize(
        ("residual", "n_outer_run"),
        [
            pytest.param(None, N_OUTER, id="no-control"),
            pytest.param({"p": -1.0}, N_OUTER, id="unsatisfiable"),
            pytest.param({"p": 1e20, "U": 1e20}, 2, id="loose"),
        ],
    )
    def test_residual_control_limits_outer_correctors(
        self,
        tmp_path: Path,
        residual: dict[str, float] | None,
        n_outer_run: int,
    ) -> None:
        """A met tolerance leaves the outer loop after one extra pass.

        ``Pimple.step`` marks the corrector after convergence as the final
        one, so loose control runs two outer correctors instead of
        ``nOuterCorrectors = 3``. ``StepResult.converged`` stays false and
        every step is taken: only steady SIMPLE runs stop on convergence.
        """
        config = build_flow_case(
            tmp_path,
            algorithm="PIMPLE",
            end_time=2 * DELTA_T,
            delta_t=DELTA_T,
            n_outer=N_OUTER,
            residual=residual,
        )
        steps = run_perturbed(config)
        assert [step.index for step in steps] == [1, 2]
        assert steps[-1].time == pytest.approx(2 * DELTA_T)
        for step in steps:
            assert step.converged is False
            assert len(step.records) == n_outer_run * SOLVES_PER_OUTER

    def test_final_flux_is_divergence_free(self, tmp_path: Path) -> None:
        """Velocity and pressure are finite and the final flux is solenoidal.

        The last pressure solve of the last outer corrector enforces
        ``div(phi) = 0`` up to the ``1e-8`` PCG tolerance.
        """
        config = build_flow_case(
            tmp_path, algorithm="PIMPLE", end_time=2 * DELTA_T, delta_t=DELTA_T
        )
        state = run_perturbed(config)[-1]
        assert torch.isfinite(state.velocity.data).all()
        assert torch.isfinite(state.pressure.data).all()
        divergence = gauss_div(state.phi.grid, state.phi)
        assert divergence.abs().max() < 1e-6

    def test_with_turbulence_keeps_the_driver_and_its_settings(
        self, tmp_path: Path
    ) -> None:
        """The iteration swap is checked in ``coupling/test_iteration.py``."""
        config = build_flow_case(
            tmp_path, algorithm="PIMPLE", end_time=DELTA_T, delta_t=DELTA_T
        )
        configured = Runner.from_config(config).prepare().algorithm
        assert isinstance(configured, Pimple)
        turbulence_model = StubTurbulence()
        swapped = configured.with_turbulence(turbulence_model)
        assert isinstance(swapped, Pimple)
        assert swapped.iteration.turbulence is turbulence_model
        assert swapped.archive is configured.archive
        assert swapped.config is configured.config


@pytest.mark.gpu
def test_cuda_matches_cpu(tmp_path: Path) -> None:
    """Final ``U`` and ``p`` of two PIMPLE steps agree on CUDA.

    The linear solves are iterative (PCG and PBiCGStab, stopped at
    ``1e-8``), so reductions in a different order change the iterates by
    round-off that the solver tolerance does not amplify. ``1e-8`` bounds
    that difference for float64 fields of order one. Both runs share the
    output directory; ``overwrite_file`` is true.
    """

    def final_flow(device: str) -> tuple[Tensor, Tensor]:
        config = build_flow_case(
            tmp_path,
            algorithm="PIMPLE",
            end_time=2 * DELTA_T,
            delta_t=DELTA_T,
            n_outer=N_OUTER,
            device=device,
        )
        final = run_perturbed(config)[-1]
        return final.velocity.data, final.pressure.data

    assert_case_matches_cuda(final_flow, rtol=1e-8, atol=1e-8)
