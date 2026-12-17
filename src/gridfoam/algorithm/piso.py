"""Transient PISO pressure–velocity coupling.

One time step archives old levels, then runs one
:class:`~gridfoam.algorithm.coupling.iteration.CouplingIteration`::

    archive (U, φ, turb, coupled) → viscosity → predictor → coupled
    → nCorrectors pressure (no p relax, ddtCorr) → hook → turbulence
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import final, override

from gridfoam.algorithm.coupling.archive import OldTimeArchive
from gridfoam.algorithm.coupling.corrector import (
    PressureCorrector,
    PressureOptions,
)
from gridfoam.algorithm.coupling.interfaces import (
    IBodyForce,
    ICoupledStage,
    ITimeArchive,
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
from gridfoam.algorithm.result import AlgorithmResult
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.equation.context import SolvePass, SolverContext
from gridfoam.meta.config import (
    PISOAlgorithm,
    TurbulenceConfig,
)
from gridfoam.meta.enums import SolverGradMode
from gridfoam.physics.turbulence.interfaces import ITurbulenceModel


@final
class Piso(IFlowAlgorithm):
    """Transient PISO: archive once, then one coupling iteration.

    Parameters
    ----------
    archive : ITimeArchive
        Stores old time levels at the start of each step.
    iteration : CouplingIteration
        Stages run once per step. The pressure corrector should use
        ``nCorrectors``, ``ddtCorr`` and the final pressure solver.
    """

    def __init__(
        self, archive: ITimeArchive, iteration: CouplingIteration
    ) -> None:
        self.archive = archive
        self.iteration = iteration

    @classmethod
    def from_config(
        cls,
        context: SolverContext,
        config: PISOAlgorithm,
        *,
        turbulence_model: TurbulenceConfig | None = None,
        body_forces: Sequence[IBodyForce] = (),
        coupled: Sequence[ICoupledStage] = (),
    ) -> Piso:
        """Build the default PISO stages from case settings.

        Parameters
        ----------
        context : SolverContext
            Discretization, solvers and term weights.
        config : PISOAlgorithm
            Pressure correctors, momentum predictor and the reference pressure.
        turbulence_model : TurbulenceConfig, optional
            Turbulence model corrected after the pressure solve.
        body_forces : sequence of IBodyForce, optional
            Forces of the momentum predictor and the pressure corrector,
            such as buoyancy.
        coupled : sequence of ICoupledStage, optional
            Stages solved before the pressure equation, such as
            temperature.

        Returns
        -------
        Piso
            Algorithm with the default stages.
        """
        pressure = PressureCorrector(
            context,
            config,
            PressureOptions.for_piso(config),
            body_forces=body_forces,
        )
        iteration = coupling_iteration(
            context,
            pressure,
            momentum_predictor=config.momentum_predictor,
            turbulence=make_turbulence_model(context, turbulence_model),
            body_forces=body_forces,
            coupled=coupled,
        )
        archive = OldTimeArchive(
            context.scheme,
            iteration.coupled,
            ddt_corr=pressure.options.ddt_corr,
        )
        return cls(archive, iteration)

    def with_turbulence(self, turbulence: ITurbulenceModel | None) -> Piso:
        """Copy whose iteration corrects ``turbulence`` instead.

        Parameters
        ----------
        turbulence : ITurbulenceModel or None
            Model corrected after pressure; ``None`` for laminar flow.

        Returns
        -------
        Piso
            Algorithm with its other stages and settings kept.
        """
        return Piso(self.archive, self.iteration.with_turbulence(turbulence))

    @override
    def step(
        self,
        state: CouplingState,
        time: StepTime,
        *,
        after_pressure: IAfterPressureCorrection | None = None,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    ) -> AlgorithmResult:
        """One time step of PISO.

        Velocity, flux, temperature and turbulence are archived with
        ``dt0`` first. The momentum matrix is built once and reused by
        every pressure corrector. Turbulence is corrected once, after the
        pressure loop. At startup use ``dt0=dt``.

        Parameters
        ----------
        state : CouplingState
            Fields at the end of the previous step.
        time : StepTime
            ``dt`` advances this step; ``dt0`` is the previous width.
        after_pressure : IAfterPressureCorrection, optional
            Called once with the corrected state.
        grad_mode : SolverGradMode, optional
            ``adjoint`` uses one transposed solve; ``unrolled`` records
            the Krylov iteration.

        Returns
        -------
        AlgorithmResult
            State and solve records after one step, with ``converged``
            left false.

        Raises
        ------
        ValueError
            ``dt`` or ``dt0`` is omitted.
        """
        time.require_transient()
        # One archive, then the same iteration SIMPLE runs once.
        state = self.archive.archive(state, time)
        result = self.iteration.run(
            state,
            time,
            SolvePass(grad_mode=grad_mode),
            after_pressure=after_pressure,
        )
        return AlgorithmResult(result.state, result.records, False, 1)
