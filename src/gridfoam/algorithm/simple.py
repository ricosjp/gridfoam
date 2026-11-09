"""Steady SIMPLE pressure–velocity coupling.

One step is one
:class:`~gridfoam.algorithm.coupling.iteration.CouplingIteration`
without time derivatives::

    viscosity → predictor → energy → one relaxed pressure corrector
    → after-pressure hook → turbulence
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import override

from torch import Tensor

from gridfoam.algorithm.coupling.corrector import PressureCorrector
from gridfoam.algorithm.coupling.iteration import (
    CouplingIteration,
    coupling_iteration,
)
from gridfoam.algorithm.interfaces import (
    IAfterPressureCorrection,
    IFlowAlgorithm,
)
from gridfoam.algorithm.result import AlgorithmResult, residuals_met
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.config import (
    BoussinesqConfig,
    SIMPLEAlgorithm,
    TurbulenceConfig,
)
from gridfoam.meta.enums import EquationName, SolverGradMode
from gridfoam.meta.term_names import TermName
from gridfoam.physics.turbulence.transport.factory import make_turbulence


class Simple(IFlowAlgorithm):
    """Steady SIMPLE: one coupling iteration per step, no time history.

    Parameters
    ----------
    iteration : CouplingIteration
        Stages run once per step. The pressure corrector should relax
        pressure and use one corrector.
    config : SIMPLEAlgorithm
        Residual control checked after each step.
    """

    def __init__(
        self, iteration: CouplingIteration, config: SIMPLEAlgorithm
    ) -> None:
        self.iteration = iteration
        self.config = config

    @classmethod
    def from_config(
        cls,
        scheme: IDiscretization,
        solution: ISolverProvider,
        config: SIMPLEAlgorithm,
        *,
        turbulence_model: TurbulenceConfig | None = None,
        heat: BoussinesqConfig | None = None,
        operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
        memories: Mapping[EquationName, CrankNicolsonMemory] | None = None,
    ) -> Simple:
        """Build the default SIMPLE stages from case settings.

        ``consistent`` selects SIMPLEC. Pressure is relaxed when
        ``relaxationFactors`` names it.

        Parameters
        ----------
        scheme : IDiscretization
            ``fvSchemes`` lookup.
        solution : ISolverProvider
            Linear solvers and relaxation factors selected by field name.
        config : SIMPLEAlgorithm
            Pressure correction, reference pressure and residual control.
        turbulence_model : TurbulenceConfig, optional
            Turbulence model corrected after the pressure solve.
        heat : BoussinesqConfig, optional
            Buoyancy and temperature-equation settings.
        operators : mapping, optional
            Weights keyed by ``(equation name, term name)``.
        memories : mapping, optional
            Crank-Nicolson histories keyed by equation name, used only by
            the turbulence model.

        Returns
        -------
        Simple
            Algorithm with the default stages.
        """
        turbulence = (
            None
            if turbulence_model is None
            else make_turbulence(
                turbulence_model,
                scheme,
                solution,
                operators=operators,
                memories=memories,
            )
        )
        pressure = PressureCorrector(
            scheme,
            solution,
            config,
            n_correctors=1,
            relax_pressure=True,
            ddt_corr=False,
            consistent=config.consistent,
            floor_consistent=False,
            heat=heat,
            operators=operators,
        )
        iteration = coupling_iteration(
            scheme,
            solution,
            pressure,
            predictor=config.momentum_predictor,
            turbulence=turbulence,
            heat=heat,
            operators=operators,
        )
        return cls(iteration, config)

    @override
    def step(
        self,
        state: CouplingState,
        time: StepTime,
        *,
        after_pressure: IAfterPressureCorrection | None = None,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
        initial_residuals: Mapping[str, float] | None = None,
    ) -> AlgorithmResult:
        """One SIMPLE iteration without time derivatives.

        Parameters
        ----------
        state : CouplingState
            Fields at the start of the iteration.
        time : StepTime
            Ignored; momentum, heat and turbulence omit ``ddt``.
        after_pressure : IAfterPressureCorrection, optional
            Called with the corrected state.
        grad_mode : SolverGradMode, optional
            ``adjoint`` uses one transposed solve; ``unrolled`` records
            the Krylov iteration.
        initial_residuals : mapping of str to float, optional
            First-iteration residuals for relative convergence when an
            external loop drives this step.

        Returns
        -------
        AlgorithmResult
            Corrected state and whether this iteration met residual
            control.
        """
        # Steady iteration: viscosity, predictor, energy, pressure, turbulence.
        result = self.iteration.run(
            state,
            StepTime.steady(),
            after_pressure=after_pressure,
            grad_mode=grad_mode,
        )
        converged = residuals_met(
            result.records,
            self.config.residual_control,
            initial_residuals=initial_residuals,
        )
        return AlgorithmResult(
            result.state, tuple(result.records), converged, 1
        )

    def run(
        self,
        state: CouplingState,
        n_steps: int,
        *,
        after_pressure: IAfterPressureCorrection | None = None,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    ) -> AlgorithmResult:
        """Run SIMPLE with a fixed baseline for relative convergence.

        Parameters
        ----------
        state : CouplingState
            Initial fields of the iteration loop.
        n_steps : int
            Maximum number of iterations to run.
        after_pressure : IAfterPressureCorrection, optional
            Called after each pressure correction.
        grad_mode : SolverGradMode, optional
            ``adjoint`` uses one transposed solve; ``unrolled`` records
            the Krylov iteration.

        Returns
        -------
        AlgorithmResult
            Last iteration, with ``n_iterations`` set to the number run.

        Raises
        ------
        ValueError
            ``n_steps`` is less than one.
        """
        if n_steps < 1:
            raise ValueError("SIMPLE needs at least one iteration")
        current = AlgorithmResult(state, (), False, 0)
        # Iteration 1 supplies the relative-residual baseline.
        initial_residuals: dict[str, float] | None = None
        for step in range(n_steps):
            current = self.step(
                current.state,
                StepTime.steady(),
                after_pressure=after_pressure,
                initial_residuals=initial_residuals,
                grad_mode=grad_mode,
            )
            if initial_residuals is None:
                initial_residuals = {
                    record.name: record.performance.initial_residual
                    for record in current.performances
                }
            if current.converged:
                return replace(current, n_iterations=step + 1)
        return replace(current, n_iterations=n_steps)
