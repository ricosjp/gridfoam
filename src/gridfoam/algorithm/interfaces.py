"""Contract for one pressure–velocity algorithm.

An algorithm advances a :class:`~gridfoam.algorithm.state.CouplingState`
by one step. SIMPLE, PISO and PIMPLE differ only in how they archive time
levels and repeat one
:class:`~gridfoam.algorithm.coupling.iteration.CouplingIteration`; the
stages of that iteration are defined in
:mod:`gridfoam.algorithm.coupling.interfaces`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from gridfoam.algorithm.result import AlgorithmResult, StageResult
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.equation.context import SolvePass
from gridfoam.meta.enums import SolverGradMode


class IAfterPressureCorrection(ABC):
    """Called after one pressure–velocity correction.

    The hook receives the corrected state and returns the state the
    iteration continues with, together with the solves it performed.
    """

    @abstractmethod
    def apply(self, state: CouplingState, solve_pass: SolvePass) -> StageResult:
        """Receive the flow immediately after the pressure correction.

        Parameters
        ----------
        state : CouplingState
            Fields after this correction. Turbulence is not yet corrected.
        solve_pass : SolvePass
            ``Final`` selection and differentiation of the pass that
            produced ``state``; the hook's own solves follow it.

        Returns
        -------
        StageResult
            State carrying fields the hook solved, and its solve records.
        """


class IFlowAlgorithm(ABC):
    """Advance velocity, pressure and flux by one coupling step.

    Evolving fields are passed to ``step``. Solver settings and stages
    belong to the implementation.

    Notes
    -----
    Adjoint methods live in ``gridfoam.adjoint`` and replay these steps
    through explicit problem adapters. The initial adapter covers laminar
    SIMPLE; transient adjoints need their own time-history treatment.
    """

    @abstractmethod
    def step(
        self,
        state: CouplingState,
        time: StepTime,
        *,
        after_pressure: IAfterPressureCorrection | None = None,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    ) -> AlgorithmResult:
        """Advance one coupling step and return its fields and solve records.

        Parameters
        ----------
        state : CouplingState
            Fields at the start of the step. For transient algorithms,
            velocity and flux must describe the same time level; the step
            archives both.
        time : StepTime
            Step widths. Transient algorithms require ``dt`` and ``dt0``;
            SIMPLE ignores them.
        after_pressure : IAfterPressureCorrection, optional
            Called after a pressure–velocity correction with the corrected
            state; its solve records join the step's records.
        grad_mode : SolverGradMode, optional
            ``adjoint`` differentiates with one transposed solve.
            ``unrolled`` records a Krylov iteration.

        Returns
        -------
        AlgorithmResult
            Updated state, ordered solve records and the algorithm's
            convergence status. PIMPLE convergence refers to its outer
            corrections, not the end of the transient run.
        """
