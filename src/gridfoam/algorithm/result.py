"""Results of pressure–velocity algorithms."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from gridfoam.algorithm.state import CouplingState
from gridfoam.core.fields import CellField, FaceField
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.performance import (
    SolveRecord,
    SolveRecords,
    SolverPerformance,
)
from gridfoam.meta.config import ResidualControlMap


@dataclass(frozen=True)
class Prediction:
    """Momentum predictor output passed to the pressure corrector.

    Attributes
    ----------
    velocity : CellField
        Predicted velocity, or the boundary-corrected input when the
        predictor solve is off.
    matrix : FvMatrix
        Relaxed momentum operator without pressure gradient or buoyancy.
    records : tuple of SolveRecord
        The predictor solve, or nothing when the solve is off.
    """

    velocity: CellField
    matrix: FvMatrix
    records: SolveRecords


@dataclass(frozen=True)
class FlowStep:
    """Velocity, pressure and flux after one pressure correction.

    Attributes
    ----------
    velocity, pressure : CellField
        Fields after this correction.
    phi : FaceField
        Corrected scalar volume flux.
    records : tuple of SolveRecord
        Linear solves performed by this correction, in order.
    """

    velocity: CellField
    pressure: CellField
    phi: FaceField
    records: SolveRecords


@dataclass(frozen=True)
class StageResult:
    """State and solve records returned by one stage of an iteration.

    Attributes
    ----------
    state : CouplingState
        Fields after the stage.
    records : tuple of SolveRecord
        Linear solves of this stage, in order; empty when it solved none.
    """

    state: CouplingState
    records: SolveRecords = ()


@dataclass(frozen=True)
class AlgorithmResult:
    """Fields and solve records after a coupling step.

    Attributes
    ----------
    state : CouplingState
        Velocity, pressure, flux and model fields after the step. With
        Boussinesq heat the pressure is ``p_rgh``.
    records : tuple of SolveRecord
        Momentum predictor, heat, each pressure solve and turbulence, in
        order. The pressure name is repeated once per linear solve.
    converged : bool
        True when every ``residualControl`` field's latest initial
        residual meets its absolute or relative tolerance.
    n_iterations : int
        SIMPLE iterations, or outer correctors, actually run.
    """

    state: CouplingState
    records: SolveRecords
    converged: bool
    n_iterations: int


def residuals_met(
    records: Sequence[SolveRecord],
    control: ResidualControlMap,
    *,
    initial_residuals: Mapping[str, float] | None = None,
) -> bool:
    """Every controlled field meets its absolute or relative tolerance.

    Use the latest solve of each field in the current iteration. Relative
    tolerances compare against the same measure from the first iteration
    of this loop (SIMPLE) or time step (PIMPLE). Without that baseline only
    the absolute criterion is available. Missing fields do not converge.

    Parameters
    ----------
    records : sequence of SolveRecord
        Linear solves from the current iteration, in order.
    control : ResidualControlMap
        Absolute and relative tolerances keyed by field name.
    initial_residuals : mapping of str to float, optional
        First-iteration residuals used by the relative criterion.

    Returns
    -------
    bool
        True when every named field in a nonempty control meets a
        tolerance.
    """
    if not control:
        return False
    # Last solve of each field in this iteration. Earlier passes drop out.
    latest: dict[str, SolverPerformance] = {
        record.name: record.performance for record in records
    }
    for name, entry in control.items():
        if name not in latest:
            return False
        residual = latest[name].initial_residual
        # Absolute tolerance first, else relative to the loop's first pass.
        if residual <= entry.tolerance:
            continue
        if (
            entry.rel_tol > 0
            and initial_residuals is not None
            and name in initial_residuals
            and residual <= entry.rel_tol * initial_residuals[name]
        ):
            continue
        return False
    return True
