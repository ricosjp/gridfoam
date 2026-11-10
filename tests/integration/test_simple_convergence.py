"""SIMPLE residual control can end a run before ``endTime``."""

from __future__ import annotations

from pathlib import Path

from tests.integration.algorithms.test_pressure_coupling import (
    completed_steps,
    flow_case,
)


def test_loose_residual_control_stops_before_end_time(
    tmp_path: Path,
) -> None:
    """A huge absolute tolerance stops SIMPLE on the first iteration.

    ``endTime`` is two iterations. The run returns after one because
    :attr:`RunState.converged` is set from ``residualControl``.
    """
    config = flow_case(
        tmp_path,
        end_time=2.0,
        delta_t=1.0,
        residual={"p": 1.0e20, "U": 1.0e20},
    )
    states = completed_steps(config)
    assert len(states) == 1
    assert states[0].index == 1
    assert states[0].converged is True


def test_unsatisfiable_residual_control_runs_to_end_time(
    tmp_path: Path,
) -> None:
    """A negative tolerance is never met, so SIMPLE runs both iterations."""
    config = flow_case(
        tmp_path,
        end_time=2.0,
        delta_t=1.0,
        residual={"p": -1.0},
    )
    states = completed_steps(config)
    assert [state.index for state in states] == [1, 2]
    assert all(state.converged is False for state in states)
