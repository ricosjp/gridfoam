"""Transient PISO pressure–velocity coupling.

One time step archives old levels, then runs one
:class:`~gridfoam.algorithm.coupling.iteration.CouplingIteration`::

    archive (U, φ, turb, coupled) → viscosity → predictor → coupled
    → nCorrectors pressure (no p relax, ddtCorr) → hook → turbulence
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import override

from torch import Tensor

from gridfoam.algorithm.coupling.archive import OldTimeArchive
from gridfoam.algorithm.coupling.corrector import PressureCorrector
from gridfoam.algorithm.coupling.interfaces import ICoupledStage, ITimeArchive
from gridfoam.algorithm.coupling.iteration import (
    CouplingIteration,
    coupling_iteration,
)
from gridfoam.algorithm.interfaces import (
    IAfterPressureCorrection,
    IFlowAlgorithm,
)
from gridfoam.algorithm.result import AlgorithmResult
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.config import (
    BoussinesqConfig,
    PISOAlgorithm,
    TurbulenceConfig,
)
from gridfoam.meta.enums import EquationName, SolverGradMode
from gridfoam.meta.term_names import TermName
from gridfoam.physics.turbulence.transport.factory import make_turbulence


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
        scheme: IDiscretization,
        solution: ISolverProvider,
        config: PISOAlgorithm,
        *,
        turbulence_model: TurbulenceConfig | None = None,
        heat: BoussinesqConfig | None = None,
        coupled: Sequence[ICoupledStage] | None = None,
        operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
        memories: Mapping[EquationName, CrankNicolsonMemory] | None = None,
    ) -> Piso:
        """Build the default PISO stages from case settings.

        Parameters
        ----------
        scheme : IDiscretization
            ``fvSchemes`` lookup.
        solution : ISolverProvider
            Linear solvers and relaxation factors selected by field name.
        config : PISOAlgorithm
            Number of pressure correctors and the reference pressure.
        turbulence_model : TurbulenceConfig, optional
            Turbulence model corrected after the pressure loop.
        heat : BoussinesqConfig, optional
            Buoyancy settings of momentum and pressure.
        coupled : sequence of ICoupledStage, optional
            Stages solved before the pressure equation. Omitted, ``heat``
            selects the Boussinesq temperature stage.
        operators : mapping, optional
            Weights keyed by ``(equation name, term name)``.
        memories : mapping, optional
            Crank-Nicolson histories keyed by equation name. The caller
            keeps this mapping across time steps.

        Returns
        -------
        Piso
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
            relax_pressure=False,
            ddt_corr=True,
            consistent=False,
            floor_consistent=False,
            always_final=True,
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
            heat=heat,
            coupled=coupled,
            operators=operators,
            memories=memories,
        )
        return cls(OldTimeArchive(scheme, iteration.coupled), iteration)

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
            state, time, after_pressure=after_pressure, grad_mode=grad_mode
        )
        return AlgorithmResult(result.state, tuple(result.records), False, 1)
