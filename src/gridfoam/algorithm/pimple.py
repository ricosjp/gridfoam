"""Transient PIMPLE pressure–velocity coupling.

One time step archives old levels once, then repeats
:class:`~gridfoam.algorithm.coupling.iteration.CouplingIteration` as
outer correctors::

    archive → [viscosity → predictor → coupled → nCorrectors pressure
    → hook (final outer only) → turbulence] × nOuterCorrectors
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import final, override

from gridfoam.algorithm.coupling.archive import OldTimeArchive
from gridfoam.algorithm.coupling.corrector import (
    PressureCorrector,
    PressureOptions,
)
from gridfoam.algorithm.coupling.interfaces import (
    ICoupledStage,
    ITimeArchive,
    TurbulencePolicy,
)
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
from gridfoam.linalg.performance import SolveRecord
from gridfoam.meta.config import (
    BoussinesqConfig,
    PIMPLEAlgorithm,
    TurbulenceConfig,
)
from gridfoam.meta.enums import SolverGradMode
from gridfoam.physics.turbulence.interfaces import ITurbulenceModel

logger = logging.getLogger(__name__)


@final
class Pimple(IFlowAlgorithm):
    """Transient PIMPLE: archive once, then outer coupling iterations.

    Parameters
    ----------
    archive : ITimeArchive
        Stores old time levels at the start of each step.
    iteration : CouplingIteration
        Stages run on every outer corrector.
    config : PIMPLEAlgorithm
        Number of outer correctors and residual control.
    """

    def __init__(
        self,
        archive: ITimeArchive,
        iteration: CouplingIteration,
        config: PIMPLEAlgorithm,
    ) -> None:
        self.archive = archive
        self.iteration = iteration
        self.config = config

    @classmethod
    def from_config(
        cls,
        context: SolverContext,
        config: PIMPLEAlgorithm,
        *,
        turbulence_model: TurbulenceConfig | None = None,
        heat: BoussinesqConfig | None = None,
        coupled: Sequence[ICoupledStage] | None = None,
    ) -> Pimple:
        """Build the default PIMPLE stages from case settings.

        Parameters
        ----------
        context : SolverContext
            Discretisation, solvers, term weights and the Crank-Nicolson
            histories the caller keeps across steps.
        config : PIMPLEAlgorithm
            Outer and pressure correctors, relaxation and residual control.
        turbulence_model : TurbulenceConfig, optional
            Turbulence model corrected after the pressure solve.
        heat : BoussinesqConfig, optional
            Buoyancy settings of momentum and pressure.
        coupled : sequence of ICoupledStage, optional
            Stages solved before the pressure equation. Omitted, ``heat``
            selects the Boussinesq temperature stage.

        Returns
        -------
        Pimple
            Algorithm with the default stages.
        """
        pressure = PressureCorrector(
            context, config, PressureOptions.for_pimple(config), heat=heat
        )
        iteration = coupling_iteration(
            context,
            pressure,
            momentum_predictor=config.momentum_predictor,
            turbulence=make_turbulence_model(context, turbulence_model),
            turbulence_policy=(
                TurbulencePolicy.FINAL_ONLY
                if config.turb_on_final_iter_only
                else TurbulencePolicy.EVERY_ITERATION
            ),
            heat=heat,
            coupled=coupled,
        )
        archive = OldTimeArchive(
            context.scheme,
            iteration.coupled,
            ddt_corr=pressure.options.ddt_corr,
        )
        return cls(archive, iteration, config)

    def with_turbulence(self, turbulence: ITurbulenceModel | None) -> Pimple:
        """Copy whose iteration corrects ``turbulence`` instead.

        Parameters
        ----------
        turbulence : ITurbulenceModel or None
            Model corrected after pressure; ``None`` for laminar flow.

        Returns
        -------
        Pimple
            Algorithm with its other stages and settings kept.
        """
        return type(self)(
            self.archive,
            self.iteration.with_turbulence(turbulence),
            self.config,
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
        """Archive fields and run outer correctors with a final iteration.

        The last planned outer corrector, or the one after residual
        control is met, is final: it uses ``Final`` solvers and is the
        only one that calls ``after_pressure``. The first outer corrector
        supplies the baseline of relative residual control.

        Parameters
        ----------
        state : CouplingState
            Fields at the end of the previous step.
        time : StepTime
            ``dt`` advances this step; ``dt0`` is the previous width.
        after_pressure : IAfterPressureCorrection, optional
            Called with the corrected state on the final outer iteration.
        grad_mode : SolverGradMode, optional
            ``adjoint`` uses one transposed solve; ``unrolled`` records
            the Krylov iteration.

        Returns
        -------
        AlgorithmResult
            State after the outer loop, its solve records, and whether
            residual control was met.

        Raises
        ------
        ValueError
            ``dt`` or ``dt0`` is omitted.
        """
        time.require_transient()
        config = self.config
        # Archive once. Each outer corrector repeats the coupling iteration.
        state = self.archive.archive(state, time)
        records: list[SolveRecord] = []
        initial_residuals: dict[str, float] | None = None
        converged = False
        outer = 0
        for outer in range(config.n_outer_correctors):
            final = converged or outer + 1 == config.n_outer_correctors
            logger.info("PIMPLE: iteration %d", outer + 1)
            current = self.iteration.run(
                state,
                time,
                SolvePass(final=final, grad_mode=grad_mode),
                after_pressure=after_pressure if final else None,
            )
            state = current.state
            records.extend(current.records)
            converged = residuals_met(
                current.records,
                config.residual_control,
                initial_residuals=initial_residuals,
            )
            if initial_residuals is None:
                initial_residuals = {
                    record.name: record.performance.initial_residual
                    for record in current.records
                }
            # A converged early outer still runs once more, marked final.
            if final:
                break
        return AlgorithmResult(state, tuple(records), converged, outer + 1)
