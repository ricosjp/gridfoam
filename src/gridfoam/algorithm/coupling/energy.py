"""Boussinesq heat within a pressure–velocity step.

Heat enters the coupling through two objects of
:mod:`gridfoam.algorithm.coupling.interfaces`, both built by the heat
physics module:

* :class:`BoussinesqEnergy`, the coupled stage solving temperature and
  optional radiation. It reads and writes its fields in
  ``CouplingState.fields`` (``T``, ``rhok``, ``alphat``, ``G``) and
  ``fluxes`` (``qr``).
* :class:`BoussinesqBuoyancy`, the body force that temperature exerts in
  the momentum predictor and the pressure corrector, written in the
  hydrostatic form ``-ghf snGrad(rhok)`` that OpenFOAM uses for ``phig``.
"""

from __future__ import annotations

from typing import final, override

from jaxtyping import Float
from torch import Tensor

from gridfoam.algorithm.coupling.interfaces import (
    BodyForceFlux,
    IBodyForce,
    ICoupledStage,
)
from gridfoam.algorithm.result import StageResult
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolvePass, SolverContext
from gridfoam.equation.weighted import WeightedEquation
from gridfoam.fv.operators.ddt import old_time_levels
from gridfoam.fv.operators.reconstruct import reconstruct
from gridfoam.linalg.performance import SolveRecord
from gridfoam.meta.config import BoussinesqConfig
from gridfoam.meta.config.property import RadiationConfig
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import (
    ALPHA_T,
    INCIDENT_RADIATION,
    QR,
    RHOK,
    TEMPERATURE,
    FieldName,
    K,
)
from gridfoam.meta.term_names import buoyancy_name
from gridfoam.physics.heat.buoyancy import (
    buoyancy_source,
    density_ratio,
    hydrostatic_flux,
    pressure_flux,
)
from gridfoam.physics.heat.radiation import (
    RadiationState,
    correct_radiation,
    create_radiation_state,
)
from gridfoam.physics.heat.temperature import (
    TemperatureEquation,
    refresh_alphat,
)


@final
class BoussinesqEnergy(ICoupledStage):
    """Boussinesq temperature followed by optional P1 radiation.

    A state without ``T`` in its fields passes unchanged.

    Parameters
    ----------
    context : SolverContext
        Discretization, solvers and term weights.
    heat : BoussinesqConfig
        Temperature-equation settings.
    radiation : RadiationConfig, optional
        P1 settings; ``None`` or model ``none`` leaves radiation off.
    """

    def __init__(
        self,
        context: SolverContext,
        heat: BoussinesqConfig,
        *,
        radiation: RadiationConfig | None = None,
    ) -> None:
        self.context = context
        self.heat = heat
        self.radiation = radiation

    @override
    def archive(self, state: CouplingState, time: StepTime) -> CouplingState:
        temperature = state.fields.get(TEMPERATURE)
        if temperature is None:
            return state
        _, dt0 = time.require_transient()
        levels = old_time_levels(
            self.context.scheme.ddt_scheme(TEMPERATURE).scheme
        )
        return state.with_fields(
            {TEMPERATURE: temperature.store_old_time(dt0, levels=levels)}
        )

    @override
    def solve(
        self,
        state: CouplingState,
        time: StepTime,
        solve_pass: SolvePass,
    ) -> StageResult:
        temperature = state.fields.get(TEMPERATURE)
        if temperature is None:
            return StageResult(state)
        equation = self._temperature_equation(state, temperature)
        radiation = equation.radiation
        solved = WeightedEquation(equation, self.context.operators).solve(
            temperature,
            self.context.solution,
            solve_pass,
            state.time_level(time),
        )
        temperature = solved.field
        records = [SolveRecord(TEMPERATURE, solved.performance)]
        if radiation is not None:
            radiation, performance_g = correct_radiation(
                radiation, temperature, state.phi, self.context, solve_pass
            )
            records.append(SolveRecord(INCIDENT_RADIATION, performance_g))

        updated_fields: dict[FieldName, CellField] = {
            TEMPERATURE: temperature,
            RHOK: density_ratio(temperature, self.heat),
        }
        updated_fluxes: dict[FieldName, FaceField] = {}
        if equation.alphat is not None:
            updated_fields[ALPHA_T] = equation.alphat
        if radiation is not None:
            updated_fields[INCIDENT_RADIATION] = radiation.G
            updated_fluxes[QR] = radiation.qr
        return StageResult(
            state.with_fields(updated_fields).with_fluxes(updated_fluxes),
            tuple(records),
        )

    def _temperature_equation(
        self, state: CouplingState, temperature: CellField
    ) -> TemperatureEquation:
        phi = state.phi
        fields = state.fields
        turbulence = state.turbulence_state
        molecular = state.nu_eff if turbulence is None else turbulence.nu
        eddy = None if turbulence is None else turbulence.nut
        alphat = fields.get(ALPHA_T)
        k = turbulence.get(K) if turbulence is not None else None
        if k is None:
            k = fields.get(K)
        if alphat is not None:
            alphat = refresh_alphat(alphat, phi, molecular, eddy, k, self.heat)
        radiation = self._radiation_state(state, temperature)
        return TemperatureEquation(
            self.context.scheme,
            phi,
            molecular,
            eddy,
            self.heat,
            alphat=alphat,
            radiation=radiation,
        )

    def _radiation_state(
        self, state: CouplingState, temperature: CellField
    ) -> RadiationState | None:
        """P1 state from the stored ``G`` and ``qr``, or a fresh one."""
        fresh = create_radiation_state(
            temperature.grid,
            self.radiation,
            state.fields.get(INCIDENT_RADIATION),
        )
        if fresh is None:
            return None
        qr = state.fluxes.get(QR)
        if qr is None:
            return fresh
        return RadiationState(fresh.config, fresh.G, qr)


@final
class BoussinesqBuoyancy(IBodyForce):
    """Boussinesq buoyancy ``(1 - beta (T - TRef)) g``, a body force.

    The force acts only when the state holds ``T``. The operator weight
    ``(momentum, buoyancy)``, when set, scales it in the predictor and the
    corrector alike.

    Parameters
    ----------
    context : SolverContext
        Discretization and term weights.
    heat : BoussinesqConfig
        Gravity, expansion coefficient and reference height.
    """

    def __init__(self, context: SolverContext, heat: BoussinesqConfig) -> None:
        self.context = context
        self.heat = heat

    @override
    def momentum_source(
        self, state: CouplingState
    ) -> Float[Tensor, "C 3"] | None:
        temperature = state.fields.get(TEMPERATURE)
        if temperature is None:
            return None
        force = buoyancy_source(temperature, self.heat, self.context.scheme)
        weight = self._weight()
        return force if weight is None else weight * force

    @override
    def flux(
        self, state: CouplingState, r_at_u: CellField
    ) -> BodyForceFlux | None:
        temperature = state.fields.get(TEMPERATURE)
        if temperature is None:
            return None
        scheme = self.context.scheme
        hydrostatic = hydrostatic_flux(temperature, self.heat, scheme)
        weight = self._weight()
        if weight is not None:
            hydrostatic = hydrostatic.map(lambda block: block * weight)
        phig = pressure_flux(scheme.fvc.interpolate(r_at_u), hydrostatic)
        return BodyForceFlux(phig, reconstruct(hydrostatic))

    def _weight(self) -> Tensor | None:
        return self.context.operators.get(
            (EquationName.MOMENTUM, buoyancy_name())
        )
