"""Steady SIMPLE pressure–velocity coupling.

One step is one
:class:`~gridfoam.algorithm.coupling.iteration.CouplingIteration`
without time derivatives::

    viscosity → predictor → coupled stages → one relaxed pressure corrector
    → after-pressure hook → turbulence
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import override

from torch import Tensor

from gridfoam.algorithm.coupling.corrector import PressureCorrector
from gridfoam.algorithm.coupling.interfaces import ICoupledStage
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
        coupled: Sequence[ICoupledStage] | None = None,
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
            Buoyancy settings of momentum and pressure.
        coupled : sequence of ICoupledStage, optional
            Stages solved before the pressure equation. Omitted, ``heat``
            selects the Boussinesq temperature stage.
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
            coupled=coupled,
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

        Returns
        -------
        AlgorithmResult
            Corrected state and whether this iteration met absolute
            residual control. Relative control belongs to the caller,
            which keeps the first-iteration baseline across steps.
        """
        # Steady iteration: viscosity, predictor, coupled, pressure, turbulence.
        result = self.iteration.run(
            state,
            StepTime.steady(),
            after_pressure=after_pressure,
            grad_mode=grad_mode,
        )
        converged = residuals_met(result.records, self.config.residual_control)
        return AlgorithmResult(
            result.state, tuple(result.records), converged, 1
        )
