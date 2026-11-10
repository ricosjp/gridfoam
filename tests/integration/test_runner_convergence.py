"""Steady residual control ends the run; a PIMPLE outer loop does not."""

from __future__ import annotations

from pathlib import Path

from tests.integration.algorithms.test_pressure_coupling import (
    completed_steps,
    flow_case,
)

from gridfoam.meta.field_names import PRESSURE


def test_runner_stops_when_simple_residuals_are_met(tmp_path: Path) -> None:
    """``Runner.iterate`` yields one step when SIMPLE has already converged.

    ``endTime`` asks for two iterations. The second is not started.
    """
    config = flow_case(
        tmp_path,
        end_time=2.0,
        delta_t=1.0,
        residual={"p": 1.0e20, "U": 1.0e20},
    )
    states = completed_steps(config)
    assert len(states) == 1
    assert states[0].converged is True
    assert states[-1].time == 1.0


def test_pimple_outer_convergence_does_not_stop_the_run(
    tmp_path: Path,
) -> None:
    """A converged PIMPLE outer loop still advances until ``endTime``.

    ``RunState.converged`` stays false. Each step solves pressure fewer
    times than ``nOuterCorrectors`` because the loose tolerance ends the
    outer loop after the extra final iteration.
    """
    n_outer = 3
    config = flow_case(
        tmp_path,
        algorithm="PIMPLE",
        end_time=0.2,
        delta_t=0.1,
        residual={"p": 1.0e20, "U": 1.0e20},
        n_outer=n_outer,
        n_correctors=1,
    )
    states = completed_steps(config)
    assert [state.index for state in states] == [1, 2]
    assert all(state.converged is False for state in states)
    assert states[-1].time == 0.2
    for state in states:
        n_pressure = sum(
            record.name == PRESSURE for record in state.performances
        )
        assert 0 < n_pressure < n_outer
