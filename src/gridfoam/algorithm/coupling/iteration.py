"""One outer iteration of pressure–velocity coupling.

SIMPLE, PISO and PIMPLE all run this sequence; they differ in the stages
they inject and in how often they repeat it::

    viscosity → momentum predictor → coupled stages → pressure corrector
    → after-pressure hook → turbulence (per TurbulencePolicy)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from gridfoam.algorithm.coupling.energy import BoussinesqEnergy
from gridfoam.algorithm.coupling.interfaces import (
    ICoupledStage,
    IMomentumPredictor,
    IPressureCorrector,
    IViscosityStage,
    TurbulencePolicy,
)
from gridfoam.algorithm.coupling.predictor import (
    MomentumAssembler,
    MomentumPredictor,
    TurbulentViscosity,
)
from gridfoam.algorithm.interfaces import IAfterPressureCorrection
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.equation.context import SolvePass, SolverContext
from gridfoam.linalg.performance import SolveRecords
from gridfoam.meta.config import BoussinesqConfig, TurbulenceConfig
from gridfoam.meta.config.property import RadiationConfig
from gridfoam.physics.turbulence.factory import make_turbulence
from gridfoam.physics.turbulence.interfaces import ITurbulenceModel

_DEFAULT_PASS = SolvePass()


@dataclass(frozen=True)
class IterationResult:
    """State and solve records after one outer iteration.

    Attributes
    ----------
    state : CouplingState
        Fields after the iteration.
    records : tuple of SolveRecord
        Linear solves of this iteration, in order.
    """

    state: CouplingState
    records: SolveRecords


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
    coupled : tuple of ICoupledStage
        Stages solved in order on the predicted flux, such as temperature
        with radiation. Empty for isothermal flow.
    pressure : IPressureCorrector
        Pressure equations and flux correction.
    turbulence : ITurbulenceModel or None
        Model corrected after pressure, or ``None`` to skip it.
    turbulence_policy : TurbulencePolicy
        Whether turbulence runs on every or only the final iteration.
    """

    viscosity: IViscosityStage
    predictor: IMomentumPredictor
    pressure: IPressureCorrector
    coupled: tuple[ICoupledStage, ...] = ()
    turbulence: ITurbulenceModel | None = None
    turbulence_policy: TurbulencePolicy = TurbulencePolicy.EVERY_ITERATION

    def with_turbulence(
        self, turbulence: ITurbulenceModel | None
    ) -> CouplingIteration:
        """Copy that corrects and reads ``turbulence``.

        Both the viscosity stage and the corrected model change, so
        momentum sees the ``nuEff`` the model produces.

        Parameters
        ----------
        turbulence : ITurbulenceModel or None
            Model corrected after pressure; ``None`` for laminar flow.

        Returns
        -------
        CouplingIteration
            Iteration with the other stages kept.
        """
        return replace(
            self,
            viscosity=TurbulentViscosity(turbulence),
            turbulence=turbulence,
        )

    def run(
        self,
        state: CouplingState,
        time: StepTime,
        solve_pass: SolvePass = _DEFAULT_PASS,
        *,
        after_pressure: IAfterPressureCorrection | None = None,
    ) -> IterationResult:
        """Run every stage once on already archived fields.

        Parameters
        ----------
        state : CouplingState
            Fields at the start of the iteration.
        time : StepTime
            Step widths; ``dt=None`` omits time derivatives.
        solve_pass : SolvePass, optional
            ``Final`` solvers and relaxation in every stage, and the
            differentiation of the linear solves.
        after_pressure : IAfterPressureCorrection, optional
            Called with the corrected state before turbulence.

        Returns
        -------
        IterationResult
            Fields after the iteration and its linear solves.
        """
        # Effective viscosity for the momentum equation (nu + nut).
        state = self.viscosity.apply(state)

        # Momentum predictor. The matrix keeps A and H without grad(p).
        prediction = self.predictor.predict(state, time, solve_pass)
        state = replace(state, velocity=prediction.velocity)
        records = list(prediction.records)

        # Temperature, radiation and other fields on the predicted flow.
        for stage in self.coupled:
            solved = stage.solve(state, time, solve_pass)
            state = solved.state
            records.extend(solved.records)

        # rAU, HbyA, phiHbyA, the pressure equation, then phi and U.
        corrected = self.pressure.correct(
            state, prediction.matrix, time, solve_pass
        )
        state = replace(
            state,
            velocity=corrected.velocity,
            pressure=corrected.pressure,
            phi=corrected.phi,
        )
        records.extend(corrected.records)

        # The hook sees the corrected flow before turbulence changes it.
        if after_pressure is not None:
            hooked = after_pressure.apply(state)
            state = hooked.state
            records.extend(hooked.records)

        # Turbulence transport on the corrected velocity and flux.
        model = self.turbulence
        turbulence_state = state.turbulence_state
        runs = (
            solve_pass.final
            or self.turbulence_policy is TurbulencePolicy.EVERY_ITERATION
        )
        if model is not None and turbulence_state is not None and runs:
            turbulence_state = model.correct(
                state.velocity,
                state.phi,
                turbulence_state,
                solve_pass,
                state.time_level(time),
            )
            records.extend(turbulence_state.records)
            state = replace(state, turbulence_state=turbulence_state)
        return IterationResult(state, tuple(records))


def coupling_iteration(
    context: SolverContext,
    pressure: IPressureCorrector,
    *,
    momentum_predictor: bool,
    turbulence: ITurbulenceModel | None = None,
    turbulence_policy: TurbulencePolicy = TurbulencePolicy.EVERY_ITERATION,
    heat: BoussinesqConfig | None = None,
    coupled: Sequence[ICoupledStage] | None = None,
) -> CouplingIteration:
    """Default viscosity, predictor and coupled stages around ``pressure``.

    Parameters
    ----------
    context : SolverContext
        Discretisation, solvers, term weights and time histories. A
        steady algorithm passes it without histories.
    pressure : IPressureCorrector
        Pressure stage, which carries the algorithm-specific options.
    momentum_predictor : bool
        Solve the momentum predictor (``momentumPredictor``); otherwise
        only assemble the momentum matrix.
    turbulence : ITurbulenceModel, optional
        Model corrected after pressure.
    turbulence_policy : TurbulencePolicy, optional
        Whether turbulence runs on every or only the final iteration.
    heat : BoussinesqConfig, optional
        Buoyancy settings of the momentum predictor.
    coupled : sequence of ICoupledStage, optional
        Stages solved before the pressure equation. Omitted, ``heat``
        selects one :class:`BoussinesqEnergy` without radiation and its
        absence selects none.

    Returns
    -------
    CouplingIteration
        Stages in the fixed coupling order.
    """
    if coupled is None:
        coupled = default_coupled_stages(context, heat)
    return CouplingIteration(
        viscosity=TurbulentViscosity(turbulence),
        predictor=MomentumPredictor(context, heat=heat)
        if momentum_predictor
        else MomentumAssembler(context),
        pressure=pressure,
        coupled=tuple(coupled),
        turbulence=turbulence,
        turbulence_policy=turbulence_policy,
    )


def default_coupled_stages(
    context: SolverContext,
    heat: BoussinesqConfig | None,
    *,
    radiation: RadiationConfig | None = None,
) -> tuple[ICoupledStage, ...]:
    """Coupled stages a case's physical properties select.

    Parameters
    ----------
    context : SolverContext
        Discretisation, solvers, term weights and time histories.
    heat : BoussinesqConfig or None
        Boussinesq settings; ``None`` means isothermal flow.
    radiation : RadiationConfig, optional
        P1 radiation solved after temperature.

    Returns
    -------
    tuple of ICoupledStage
        ``BoussinesqEnergy`` for a heated case, else nothing.
    """
    if heat is None:
        return ()
    return (BoussinesqEnergy(context, heat, radiation=radiation),)


def make_turbulence_model(
    context: SolverContext, model: TurbulenceConfig | None
) -> ITurbulenceModel | None:
    """Turbulence model of a driver, or ``None`` for an unmodelled flow.

    Parameters
    ----------
    context : SolverContext
        Discretisation, solvers, term weights and time histories.
    model : TurbulenceConfig or None
        Closure from the case.

    Returns
    -------
    ITurbulenceModel or None
        The model the driver corrects after pressure.
    """
    if model is None:
        return None
    return make_turbulence(model, context)
