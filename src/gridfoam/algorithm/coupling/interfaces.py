"""Stages of one pressure–velocity coupling iteration.

A transient algorithm first archives old time levels once per step::

    ITimeArchive.archive         flow, turbulence, then each ICoupledStage

Each outer iteration then calls, in this order::

    IViscosityStage.apply        effective viscosity for momentum
    IMomentumPredictor.predict   relaxed momentum matrix and predictor
    ICoupledStage.solve          temperature, radiation, scalars ...
    IPressureCorrector.correct   pressure equations and flux correction
    (after-pressure hook)
    ITurbulenceModel.correct     when the TurbulencePolicy allows it

Every stage returns new fields instead of mutating its input state, so a
step can be replayed for fixed-point adjoints.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

from gridfoam.algorithm.result import FlowStep
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.core.fields import CellField
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.performance import SolveRecord
from gridfoam.meta.enums import SolverGradMode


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
    records : list of SolveRecord
        The predictor solve, or an empty list. Later stages append to it.
    """

    velocity: CellField
    matrix: FvMatrix
    records: list[SolveRecord]


class TurbulencePolicy(StrEnum):
    """When an outer iteration corrects the turbulence model."""

    EVERY_ITERATION = "every_iteration"
    """Correct after every pressure correction."""
    FINAL_ONLY = "final_only"
    """Correct only on the final outer iteration (``turbOnFinalIterOnly``)."""


class ITimeArchive(ABC):
    """Store old time levels once at the start of a step."""

    @abstractmethod
    def archive(self, state: CouplingState, time: StepTime) -> CouplingState:
        """Return the state with its transported fields archived.

        Parameters
        ----------
        state : CouplingState
            Fields at the end of the previous step.
        time : StepTime
            Step widths; ``dt0`` is stored with the archived level.

        Returns
        -------
        CouplingState
            State whose transported fields carry ``old_time``.
        """


class IViscosityStage(ABC):
    """Select the viscosity used by the momentum equation."""

    @abstractmethod
    def apply(self, state: CouplingState) -> CouplingState:
        """Return the state with ``nu_eff`` ready for momentum.

        Parameters
        ----------
        state : CouplingState
            Current fields.

        Returns
        -------
        CouplingState
            State whose ``nu_eff`` and ``turbulence_state`` are consistent.
        """


class IMomentumPredictor(ABC):
    """Assemble the momentum matrix and optionally solve the predictor."""

    @abstractmethod
    def predict(
        self,
        state: CouplingState,
        time: StepTime,
        *,
        final: bool,
        grad_mode: SolverGradMode,
    ) -> Prediction:
        """Assemble momentum on the current flux and predict velocity.

        Parameters
        ----------
        state : CouplingState
            Fields after the viscosity stage.
        time : StepTime
            Step widths; ``dt=None`` omits the time derivative.
        final : bool
            Select ``Final`` solvers and relaxation.
        grad_mode : SolverGradMode
            Adjoint or unrolled linear solve.

        Returns
        -------
        Prediction
            Predicted velocity, relaxed matrix and solve records.
        """


class ICoupledStage(ABC):
    """Fields solved on the predicted flow, before the pressure equation.

    Temperature with radiation is one such stage; a passive scalar or a
    species would be another. A stage keeps its fields in
    ``CouplingState.fields`` and ``fluxes`` under their own names and
    archives them itself, so adding one changes neither the state nor
    the algorithms.
    """

    @abstractmethod
    def archive(self, state: CouplingState, time: StepTime) -> CouplingState:
        """Store the old time levels of this stage's fields.

        Called once at the start of a transient step. A stage without a
        time derivative returns ``state`` unchanged.

        Parameters
        ----------
        state : CouplingState
            Fields at the end of the previous step.
        time : StepTime
            Step widths; ``dt0`` is stored with the archived level.

        Returns
        -------
        CouplingState
            State whose fields of this stage carry ``old_time``.
        """

    @abstractmethod
    def solve(
        self,
        state: CouplingState,
        time: StepTime,
        records: list[SolveRecord],
        *,
        final: bool,
        grad_mode: SolverGradMode,
    ) -> CouplingState:
        """Return the state with this stage's fields solved.

        Parameters
        ----------
        state : CouplingState
            Fields after the momentum predictor and earlier stages.
        time : StepTime
            Step widths; ``dt=None`` omits the time derivative.
        records : list of SolveRecord
            Linear solves of this iteration. New records are appended.
        final : bool
            Select ``Final`` solvers and relaxation.
        grad_mode : SolverGradMode
            Adjoint or unrolled linear solve.

        Returns
        -------
        CouplingState
            State with the solved fields.
        """


class IPressureCorrector(ABC):
    """Solve the pressure equations on a frozen momentum matrix."""

    @abstractmethod
    def correct(
        self,
        state: CouplingState,
        matrix: FvMatrix,
        time: StepTime,
        *,
        final: bool,
        grad_mode: SolverGradMode,
    ) -> FlowStep:
        """Correct pressure, flux and velocity.

        Parameters
        ----------
        state : CouplingState
            Fields after the coupled stages.
        matrix : FvMatrix
            Relaxed momentum operator from the predictor.
        time : StepTime
            Step widths used by ``ddtCorr``.
        final : bool
            Select ``Final`` solvers and relaxation.
        grad_mode : SolverGradMode
            Adjoint or unrolled linear solve.

        Returns
        -------
        FlowStep
            Corrected velocity, pressure and flux with the pressure solves.
        """
