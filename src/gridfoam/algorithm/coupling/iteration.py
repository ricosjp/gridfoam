"""One outer iteration of pressure–velocity coupling.

SIMPLE, PISO and PIMPLE all run this sequence; they differ in the stages
they inject and in how often they repeat it::

    viscosity → momentum predictor → energy → pressure corrector
    → after-pressure hook → turbulence (per TurbulencePolicy)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from torch import Tensor

from gridfoam.algorithm.coupling.energy import BoussinesqEnergy, NoEnergy
from gridfoam.algorithm.coupling.interfaces import (
    IEnergyStage,
    IMomentumPredictor,
    IPressureCorrector,
    IViscosityStage,
    TurbulencePolicy,
)
from gridfoam.algorithm.coupling.predict import (
    MomentumPredictor,
    TurbulentViscosity,
)
from gridfoam.algorithm.interfaces import IAfterPressureCorrection
from gridfoam.algorithm.result import SolveRecord
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.config import BoussinesqConfig
from gridfoam.meta.enums import EquationName, SolverGradMode
from gridfoam.meta.term_names import TermName
from gridfoam.physics.turbulence.transport.interfaces import ITurbulenceModel


@dataclass(frozen=True)
class IterationResult:
    """State and solve records after one outer iteration.

    Attributes
    ----------
    state : CouplingState
        Fields after the iteration.
    records : list of SolveRecord
        Linear solves of this iteration, in order.
    """

    state: CouplingState
    records: list[SolveRecord]


@dataclass(frozen=True)
class CouplingIteration:
    """Stages of one outer iteration, called in a fixed order.

    Replace a stage with :func:`dataclasses.replace` to change one part of
    the algorithm while keeping the order.

    Attributes
    ----------
    viscosity : IViscosityStage
        Effective viscosity for momentum.
    predictor : IMomentumPredictor
        Momentum matrix and predictor solve.
    energy : IEnergyStage
        Temperature and radiation on the predicted flux.
    pressure : IPressureCorrector
        Pressure equations and flux correction.
    turbulence : ITurbulenceModel or None
        Model corrected after pressure, or ``None`` to skip it.
    turbulence_policy : TurbulencePolicy
        Whether turbulence runs on every or only the final iteration.
    """

    viscosity: IViscosityStage
    predictor: IMomentumPredictor
    energy: IEnergyStage
    pressure: IPressureCorrector
    turbulence: ITurbulenceModel | None = None
    turbulence_policy: TurbulencePolicy = TurbulencePolicy.EVERY_ITERATION

    def run(
        self,
        state: CouplingState,
        time: StepTime,
        *,
        final: bool = False,
        after_pressure: IAfterPressureCorrection | None = None,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    ) -> IterationResult:
        """Run every stage once on already archived fields.

        Parameters
        ----------
        state : CouplingState
            Fields at the start of the iteration.
        time : StepTime
            Step widths; ``dt=None`` omits time derivatives.
        final : bool, optional
            Select ``Final`` solvers and relaxation in every stage.
        after_pressure : IAfterPressureCorrection, optional
            Called with the corrected state before turbulence.
        grad_mode : SolverGradMode, optional
            ``adjoint`` uses one transposed solve; ``unrolled`` records
            the Krylov iteration.

        Returns
        -------
        IterationResult
            Fields after the iteration and its linear solves.
        """
        # Effective viscosity for the momentum equation (nu + nut).
        state = self.viscosity.apply(state)

        # Momentum predictor. The matrix keeps A and H without grad(p).
        prediction = self.predictor.predict(
            state, time, final=final, grad_mode=grad_mode
        )
        state = replace(state, velocity=prediction.velocity)
        records = prediction.records

        # Temperature and radiation on the predicted velocity.
        state = self.energy.solve(
            state, time, records, final=final, grad_mode=grad_mode
        )

        # rAU, HbyA, phiHbyA, the pressure equation, then phi and U.
        corrected = self.pressure.correct(
            state, prediction.matrix, time, final=final, grad_mode=grad_mode
        )
        state = replace(
            state,
            velocity=corrected.velocity,
            pressure=corrected.pressure,
            phi=corrected.phi,
        )
        records.extend(corrected.performances)

        # The hook sees the corrected flow before turbulence changes it.
        if after_pressure is not None:
            after_pressure(state, records)

        # Turbulence transport on the corrected velocity and flux.
        model = self.turbulence
        turbulence_state = state.turbulence_state
        runs = (
            final or self.turbulence_policy is TurbulencePolicy.EVERY_ITERATION
        )
        if model is not None and turbulence_state is not None and runs:
            turbulence_state = model.correct(
                state.velocity,
                state.phi,
                turbulence_state,
                dt=time.dt,
                r_delta_t=time.r_delta_t,
                final=final,
                grad_mode=grad_mode,
            )
            records.extend(turbulence_state.performances)
            state = replace(state, turbulence_state=turbulence_state)
        return IterationResult(state, records)


def coupling_iteration(
    scheme: IDiscretization,
    solution: ISolverProvider,
    pressure: IPressureCorrector,
    *,
    predictor: bool,
    turbulence: ITurbulenceModel | None = None,
    turbulence_policy: TurbulencePolicy = TurbulencePolicy.EVERY_ITERATION,
    heat: BoussinesqConfig | None = None,
    operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
    memories: Mapping[EquationName, CrankNicolsonMemory] | None = None,
) -> CouplingIteration:
    """Default viscosity, predictor and energy stages around ``pressure``.

    Parameters
    ----------
    scheme : IDiscretization
        ``fvSchemes`` lookup.
    solution : ISolverProvider
        Linear solvers and relaxation factors.
    pressure : IPressureCorrector
        Pressure stage, which carries the algorithm-specific options.
    predictor : bool
        Solve the momentum predictor (``momentumPredictor``).
    turbulence : ITurbulenceModel, optional
        Model corrected after pressure.
    turbulence_policy : TurbulencePolicy, optional
        Whether turbulence runs on every or only the final iteration.
    heat : BoussinesqConfig, optional
        Buoyancy and temperature settings; ``None`` selects
        :class:`NoEnergy`.
    operators : mapping, optional
        Weights keyed by ``(equation name, term name)``.
    memories : mapping, optional
        Crank-Nicolson histories of momentum and temperature. Steady
        algorithms omit them.

    Returns
    -------
    CouplingIteration
        Stages in the fixed coupling order.
    """
    memories = {} if memories is None else memories
    energy = (
        NoEnergy()
        if heat is None
        else BoussinesqEnergy(
            scheme,
            solution,
            heat,
            operators=operators,
            memory=memories.get(EquationName.TEMPERATURE),
        )
    )
    return CouplingIteration(
        viscosity=TurbulentViscosity(turbulence),
        predictor=MomentumPredictor(
            scheme,
            solution,
            predictor=predictor,
            heat=heat,
            operators=operators,
            memory=memories.get(EquationName.MOMENTUM),
        ),
        energy=energy,
        pressure=pressure,
        turbulence=turbulence,
        turbulence_policy=turbulence_policy,
    )
