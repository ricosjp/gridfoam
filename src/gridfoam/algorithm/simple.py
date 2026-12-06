"""Steady SIMPLE pressure–velocity coupling.

One step is one
:class:`~gridfoam.algorithm.coupling.iteration.CouplingIteration`
without time derivatives::

    viscosity → predictor → coupled stages → one relaxed pressure corrector
    → after-pressure hook → turbulence
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import final, override

from gridfoam.algorithm.coupling.corrector import (
    PressureCorrector,
    PressureOptions,
)
from gridfoam.algorithm.coupling.interfaces import ICoupledStage
from gridfoam.algorithm.coupling.iteration import (
    CouplingIteration,
    coupling_iteration,
    make_turbulence_model,
)
from gridfoam.algorithm.interfaces import (
    IAfterPressureCorrection,
    IFlowAlgorithm,
)
from gridfoam.algorithm.result import AlgorithmResult, residuals_met
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.equation.context import SolvePass, SolverContext
from gridfoam.meta.config import (
    BoussinesqConfig,
    SIMPLEAlgorithm,
    TurbulenceConfig,
)
from gridfoam.meta.enums import SolverGradMode
from gridfoam.physics.turbulence.interfaces import ITurbulenceModel


@final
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
        context: SolverContext,
        config: SIMPLEAlgorithm,
        *,
        turbulence_model: TurbulenceConfig | None = None,
        heat: BoussinesqConfig | None = None,
        coupled: Sequence[ICoupledStage] | None = None,
    ) -> Simple:
        """Build the default SIMPLE stages from case settings.

        ``consistent`` selects SIMPLEC. Pressure is relaxed when
        ``relaxationFactors`` names it.

        Parameters
        ----------
        context : SolverContext
            Discretisation, solvers, term weights and the Crank-Nicolson
            histories the caller keeps across steps.
        config : SIMPLEAlgorithm
            Pressure correction, reference pressure and residual control.
        turbulence_model : TurbulenceConfig, optional
            Turbulence model corrected after the pressure solve.
        heat : BoussinesqConfig, optional
            Buoyancy settings of momentum and pressure.
        coupled : sequence of ICoupledStage, optional
            Stages solved before the pressure equation. Omitted, ``heat``
            selects the Boussinesq temperature stage.

        Returns
        -------
        Simple
            Algorithm with the default stages.
        """
        pressure = PressureCorrector(
            context, config, PressureOptions.for_simple(config), heat=heat
        )
        iteration = coupling_iteration(
            context,
            pressure,
            momentum_predictor=config.momentum_predictor,
            turbulence=make_turbulence_model(context, turbulence_model),
            heat=heat,
            coupled=coupled,
        )
        return cls(iteration, config)

    def with_turbulence(self, turbulence: ITurbulenceModel | None) -> Simple:
        """Copy whose iteration corrects ``turbulence`` instead.

        Parameters
        ----------
        turbulence : ITurbulenceModel or None
            Model corrected after pressure; ``None`` for laminar flow.

        Returns
        -------
        Simple
            Algorithm with its other stages and settings kept.
        """
        return type(self)(
            self.iteration.with_turbulence(turbulence), self.config
        )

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
            SolvePass(grad_mode=grad_mode),
            after_pressure=after_pressure,
        )
        converged = residuals_met(result.records, self.config.residual_control)
        return AlgorithmResult(result.state, result.records, converged, 1)
