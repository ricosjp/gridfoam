"""A loose PIMPLE residualControl ends the outer loop inside one step."""

from __future__ import annotations

from pathlib import Path

from tests.integration.algorithms.test_pressure_coupling import (
    completed_steps,
    flow_case,
)

from gridfoam.meta.field_names import PRESSURE


def test_loose_residual_control_ends_the_outer_loop(tmp_path: Path) -> None:
    """One time step runs fewer outer correctors than requested.

    ``nOuterCorrectors`` is three. The first pass meets the loose
    tolerance and PIMPLE runs one extra final pass, so pressure is solved
    twice. ``endTime`` is a single step; outer convergence does not have
    to equal that end time, and the run-level flag stays false.
    """
    n_outer = 3
    config = flow_case(
        tmp_path,
        algorithm="PIMPLE",
        end_time=0.1,
        delta_t=0.1,
        residual={"p": 1.0e20, "U": 1.0e20},
        n_outer=n_outer,
        n_correctors=1,
    )
    states = completed_steps(config)
    assert len(states) == 1
    state = states[0]
    assert state.converged is False
    n_pressure = sum(record.name == PRESSURE for record in state.performances)
    assert n_pressure == 2
    assert n_pressure < n_outer
