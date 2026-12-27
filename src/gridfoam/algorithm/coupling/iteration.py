"""One outer iteration of pressure–velocity coupling.

SIMPLE, PISO and PIMPLE all run this sequence; they differ in the stages
they inject and in how often they repeat it::

    viscosity → momentum predictor → coupled stages → pressure corrector
    → after-pressure hook → turbulence (per TurbulencePolicy)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from gridfoam.algorithm.coupling.corrector import (
    PressureCorrector,
    PressureOptions,
)
from gridfoam.algorithm.coupling.interfaces import (
    IBodyForce,
    ICoupledStage,
    IMomentumPredictor,
    IPressureCorrector,
    TurbulencePolicy,
)
from gridfoam.algorithm.coupling.predictor import (
    MomentumAssembler,
    MomentumPredictor,
)
from gridfoam.algorithm.interfaces import IAfterPressureCorrection
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.equation.context import SolvePass, SolverContext
from gridfoam.linalg.performance import SolveRecords
from gridfoam.meta.config import (
    PIMPLEAlgorithm,
    PISOAlgorithm,
    SIMPLEAlgorithm,
    TurbulenceConfig,
)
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
    predictor : IMomentumPredictor
        Momentum matrix and predictor solve.
    coupled : tuple of ICoupledStage
        Stages solved in order on the predicted flux, such as temperature
        with radiation. Empty for isothermal flow.
    pressure : IPressureCorrector
        Pressure equations and flux correction.
    turbulence : ITurbulenceModel or None
        Model that supplies ``nu_eff`` and is corrected after pressure,
        or ``None`` to keep the state's ``nu_eff``.
    turbulence_policy : TurbulencePolicy
        Whether turbulence runs on every or only the final iteration.
    """

    predictor: IMomentumPredictor
    pressure: IPressureCorrector
    coupled: tuple[ICoupledStage, ...] = ()
    turbulence: ITurbulenceModel | None = None
    turbulence_policy: TurbulencePolicy = TurbulencePolicy.EVERY_ITERATION

    def with_turbulence(
        self, turbulence: ITurbulenceModel | None
    ) -> CouplingIteration:
        """Copy that reads and corrects ``turbulence``.

        Parameters
        ----------
        turbulence : ITurbulenceModel or None
            Model corrected after pressure; ``None`` for laminar flow.

        Returns
        -------
        CouplingIteration
            Iteration with the other stages kept.
        """
        return replace(self, turbulence=turbulence)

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
        if self.turbulence is not None and state.turbulence_state is not None:
            turbulence_state = self.turbulence.momentum_viscosity(
                state.turbulence_state, state.velocity, state.phi
            )
            assert turbulence_state.nu_eff is not None
            state = replace(
                state,
                nu_eff=turbulence_state.nu_eff,
                turbulence_state=turbulence_state,
            )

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
            hooked = after_pressure.apply(state, solve_pass)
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


def configured_iteration(
    context: SolverContext,
    config: SIMPLEAlgorithm | PISOAlgorithm | PIMPLEAlgorithm,
    options: PressureOptions,
    *,
    turbulence_model: TurbulenceConfig | None,
    body_forces: Sequence[IBodyForce],
    coupled: Sequence[ICoupledStage],
    turbulence_policy: TurbulencePolicy = TurbulencePolicy.EVERY_ITERATION,
) -> CouplingIteration:
    """Build both momentum and pressure stages with the same body forces."""
    pressure = PressureCorrector(
        context, config, options, body_forces=body_forces
    )
    return coupling_iteration(
        context,
        pressure,
        momentum_predictor=config.momentum_predictor,
        turbulence=make_turbulence_model(context, turbulence_model),
        turbulence_policy=turbulence_policy,
        body_forces=body_forces,
        coupled=coupled,
    )


def coupling_iteration(
    context: SolverContext,
    pressure: IPressureCorrector,
    *,
    momentum_predictor: bool,
    turbulence: ITurbulenceModel | None = None,
    turbulence_policy: TurbulencePolicy = TurbulencePolicy.EVERY_ITERATION,
    body_forces: Sequence[IBodyForce] = (),
    coupled: Sequence[ICoupledStage] = (),
) -> CouplingIteration:
    """Build the default predictor and coupled stages around ``pressure``.

    Parameters
    ----------
    context : SolverContext
        Discretization, solvers and term weights.
    pressure : IPressureCorrector
        Pressure stage, which carries the algorithm-specific options.
    momentum_predictor : bool
        Solve the momentum predictor (``momentumPredictor``); otherwise
        only assemble the momentum matrix.
    turbulence : ITurbulenceModel, optional
        Model corrected after pressure.
    turbulence_policy : TurbulencePolicy, optional
        Whether turbulence runs on every or only the final iteration.
    body_forces : sequence of IBodyForce, optional
        Forces of the momentum predictor; give ``pressure`` the same
        ones.
    coupled : sequence of ICoupledStage, optional
        Stages solved before the pressure equation, such as
        :class:`~gridfoam.algorithm.coupling.energy.BoussinesqEnergy`.

    Returns
    -------
    CouplingIteration
        Stages in the fixed coupling order.
    """
    return CouplingIteration(
        predictor=MomentumPredictor(context, body_forces=body_forces)
        if momentum_predictor
        else MomentumAssembler(context),
        pressure=pressure,
        coupled=tuple(coupled),
        turbulence=turbulence,
        turbulence_policy=turbulence_policy,
    )


def make_turbulence_model(
    context: SolverContext, model: TurbulenceConfig | None
) -> ITurbulenceModel | None:
    """Turbulence model of a driver, or ``None`` for unmodeled flow.

    Parameters
    ----------
    context : SolverContext
        Discretization, solvers and term weights.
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
