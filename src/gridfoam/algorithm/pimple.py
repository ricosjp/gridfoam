"""Transient PIMPLE pressure–velocity coupling.

One time step archives old levels once, then repeats
:class:`~gridfoam.algorithm.coupling.iteration.CouplingIteration` as
outer correctors::

    archive → [viscosity → predictor → coupled → nCorrectors pressure
    → hook (final outer only) → turbulence] × nOuterCorrectors
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import override

from torch import Tensor

from gridfoam.algorithm.coupling.archive import OldTimeArchive
from gridfoam.algorithm.coupling.corrector import PressureCorrector
from gridfoam.algorithm.coupling.interfaces import (
    ICoupledStage,
    ITimeArchive,
    TurbulencePolicy,
)
from gridfoam.algorithm.coupling.iteration import (
    CouplingIteration,
    coupling_iteration,
)
from gridfoam.algorithm.interfaces import (
    IAfterPressureCorrection,
    IFlowAlgorithm,
)
from gridfoam.algorithm.result import (
    AlgorithmResult,
    SolveRecord,
    residuals_met,
)
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.config import (
    BoussinesqConfig,
    PIMPLEAlgorithm,
    TurbulenceConfig,
)
from gridfoam.meta.enums import EquationName, SolverGradMode
from gridfoam.meta.term_names import TermName
from gridfoam.physics.turbulence.transport.factory import make_turbulence

logger = logging.getLogger(__name__)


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
        scheme: IDiscretization,
        solution: ISolverProvider,
        config: PIMPLEAlgorithm,
        *,
        turbulence_model: TurbulenceConfig | None = None,
        heat: BoussinesqConfig | None = None,
        coupled: Sequence[ICoupledStage] | None = None,
        operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
        memories: Mapping[EquationName, CrankNicolsonMemory] | None = None,
    ) -> Pimple:
        """Build the default PIMPLE stages from case settings.

        Parameters
        ----------
        scheme : IDiscretization
            ``fvSchemes`` lookup.
        solution : ISolverProvider
            Linear solvers and relaxation factors selected by field name.
        config : PIMPLEAlgorithm
            Outer and pressure correctors, relaxation and residual control.
        turbulence_model : TurbulenceConfig, optional
            Turbulence model corrected after a pressure loop.
        heat : BoussinesqConfig, optional
            Buoyancy settings of momentum and pressure.
        coupled : sequence of ICoupledStage, optional
            Stages solved before the pressure equation. Omitted, ``heat``
            selects the Boussinesq temperature stage.
        operators : mapping, optional
            Weights keyed by ``(equation name, term name)``.
        memories : mapping, optional
            Crank-Nicolson histories keyed by equation name. The caller
            keeps this mapping across time steps and outer correctors.

        Returns
        -------
        Pimple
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
            n_correctors=config.n_correctors,
            relax_pressure=True,
            ddt_corr=config.ddt_corr,
            consistent=config.consistent,
            floor_consistent=True,
            heat=heat,
            operators=operators,
            memory=(
                None
                if memories is None
                else memories.get(EquationName.MOMENTUM)
            ),
        )
        iteration = coupling_iteration(
            scheme,
            solution,
            pressure,
            predictor=config.momentum_predictor,
            turbulence=turbulence,
            turbulence_policy=(
                TurbulencePolicy.FINAL_ONLY
                if config.turb_on_final_iter_only
                else TurbulencePolicy.EVERY_ITERATION
            ),
            heat=heat,
            coupled=coupled,
            operators=operators,
            memories=memories,
        )
        archive = OldTimeArchive(scheme, iteration.coupled)
        return cls(archive, iteration, config)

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
                final=final,
                after_pressure=after_pressure if final else None,
                grad_mode=grad_mode,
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
