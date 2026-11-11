"""SIMPLE on a slip channel: residual control and CPU/CUDA agreement."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pytest
import torch

from gridfoam.algorithm import CouplingState, Simple
from gridfoam.boundary.correct import correct_boundary
from gridfoam.fv.operators.div import gauss_div
from gridfoam.fv.operators.flux import flux
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import PHI, PRESSURE, VELOCITY
from gridfoam.runner.runner import Runner
from gridfoam.runner.simulation import Simulation
from gridfoam.runner.state import RunState

type CaseFactory = Callable[..., GridfoamConfig]
type StepRunner = Callable[[GridfoamConfig], list[RunState]]

LOOSE = {"p": 1e20, "U": 1e20}
UNSATISFIABLE = {"p": -1.0}


def _perturb(case: Simulation) -> None:
    """Replace the uniform start by a smooth, non-solenoidal velocity."""
    velocity = case.fields[VELOCITY]
    x = velocity.grid.cell_centers
    bump = 0.3 * torch.sin(3.0 * x[:, 0]) * torch.cos(2.0 * x[:, 1])
    data = velocity.data + torch.stack(
        [bump, 0.5 * bump, torch.zeros_like(bump)], dim=1
    )
    perturbed = correct_boundary(velocity.with_data(data))
    case.fields[VELOCITY] = perturbed
    case.fluxes[PHI] = flux(perturbed).with_name(PHI)


def _perturbed_run(config: GridfoamConfig) -> list[RunState]:
    case = Runner.from_config(config).prepare()
    _perturb(case)
    return list(Runner.from_config(config).iterate(case))


def _coupling_state(case: Simulation) -> CouplingState:
    turbulence_state = case.turbulence_state
    assert turbulence_state is not None
    nu = case.molecular_viscosity(turbulence_state.nu)
    turbulence = replace(turbulence_state, nu=nu, nu_eff=None)
    return CouplingState(
        case.fields[VELOCITY],
        case.fields[PRESSURE],
        case.fluxes[PHI],
        nu,
        turbulence_state=turbulence,
    )


class TestNumerics:
    """``residualControl`` decides when the iteration loop ends."""

    @pytest.mark.parametrize(
        ("residual", "n_steps", "converged"),
        [
            pytest.param(LOOSE, 1, True, id="loose-stops-after-one"),
            pytest.param(UNSATISFIABLE, 2, False, id="unsatisfiable-runs-all"),
        ],
    )
    def test_residual_control_ends_run(
        self,
        flow_case: CaseFactory,
        completed_steps: StepRunner,
        residual: dict[str, float],
        n_steps: int,
        converged: bool,
    ) -> None:
        """A met tolerance ends the run; a negative one never can.

        ``end_time=2`` allows two iterations, so a single step proves that
        convergence, not the clock, stopped the loop.
        """
        steps = completed_steps(flow_case(residual=residual, end_time=2))
        assert len(steps) == n_steps
        assert steps[-1].converged is converged
        assert [step.index for step in steps] == list(range(1, n_steps + 1))

    @pytest.mark.parametrize(
        ("residual", "n_iterations", "converged"),
        [
            pytest.param(LOOSE, 1, True, id="loose"),
            pytest.param(UNSATISFIABLE, 3, False, id="unsatisfiable"),
        ],
    )
    def test_run_counts_iterations(
        self,
        flow_case: CaseFactory,
        residual: dict[str, float],
        n_iterations: int,
        converged: bool,
    ) -> None:
        """``Simple.run`` reports the iterations that it actually ran."""
        case = Runner.from_config(flow_case(residual=residual)).prepare()
        assert isinstance(case.algorithm, Simple)
        result = case.algorithm.run(_coupling_state(case), 3)
        assert result.n_iterations == n_iterations
        assert result.converged is converged

    def test_corrected_flux_is_divergence_free(
        self, flow_case: CaseFactory
    ) -> None:
        """Continuity holds to the pressure-solver tolerance.

        The flux is rebuilt from the unrelaxed pressure solution, so its
        divergence is limited only by the ``1e-8`` PCG tolerance, even
        from a start that is not solenoidal.
        """
        steps = _perturbed_run(flow_case(residual=LOOSE, end_time=2))
        state = steps[-1]
        divergence = gauss_div(state.phi.grid, state.phi)
        assert torch.isfinite(divergence).all()
        assert divergence.abs().max() < 1e-4


class TestErrorHandling:
    """Invalid use of the SIMPLE driver on a prepared case."""

    def test_run_needs_one_iteration(self, flow_case: CaseFactory) -> None:
        case = Runner.from_config(flow_case()).prepare()
        assert isinstance(case.algorithm, Simple)
        with pytest.raises(ValueError, match="at least one iteration"):
            case.algorithm.run(_coupling_state(case), 0)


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
        config = flow_case(residual=UNSATISFIABLE, end_time=2, device=device)
        final[device] = _perturbed_run(config)[-1]
    for name in ("velocity", "pressure"):
        torch.testing.assert_close(
            getattr(final["cuda"], name).data.cpu(),
            getattr(final["cpu"], name).data,
            rtol=1e-8,
            atol=1e-8,
        )
