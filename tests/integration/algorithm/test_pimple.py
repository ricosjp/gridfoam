"""PIMPLE on a slip channel: outer correctors and CPU/CUDA agreement."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from gridfoam.boundary.correct import correct_boundary
from gridfoam.fv.operators.flux import flux
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import PHI, VELOCITY
from gridfoam.runner.runner import Runner
from gridfoam.runner.simulation import Simulation
from gridfoam.runner.state import RunState

type CaseFactory = Callable[..., GridfoamConfig]

DELTA_T = 0.1
N_OUTER = 3
# Linear solves per outer corrector: one for U and one for p.
SOLVES_PER_OUTER = 2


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
        flow_case: CaseFactory,
        residual: dict[str, float] | None,
        n_outer_run: int,
    ) -> None:
        """A met tolerance leaves the outer loop after one extra pass.

        ``Pimple.step`` marks the corrector after convergence as the final
        one, so loose control runs two outer correctors instead of
        ``nOuterCorrectors = 3``. ``RunState.converged`` stays false and
        every step is taken: only steady SIMPLE runs stop on convergence.
        """
        config = flow_case(
            algorithm="PIMPLE",
            end_time=2 * DELTA_T,
            delta_t=DELTA_T,
            n_outer=N_OUTER,
            residual=residual,
        )
        steps = _perturbed_run(config)
        assert [step.index for step in steps] == [1, 2]
        assert steps[-1].time == pytest.approx(2 * DELTA_T)
        for step in steps:
            assert step.converged is False
            assert len(step.records) == n_outer_run * SOLVES_PER_OUTER

    def test_fields_stay_finite(self, flow_case: CaseFactory) -> None:
        config = flow_case(
            algorithm="PIMPLE", end_time=2 * DELTA_T, delta_t=DELTA_T
        )
        state = _perturbed_run(config)[-1]
        assert torch.isfinite(state.velocity.data).all()
        assert torch.isfinite(state.pressure.data).all()
        assert torch.isfinite(state.phi.single).all()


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
            algorithm="PIMPLE",
            end_time=2 * DELTA_T,
            delta_t=DELTA_T,
            n_outer=N_OUTER,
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
