"""Temperature and radiation solved within a pressure–velocity step.

:class:`BoussinesqEnergy` is the heat stage of
:mod:`gridfoam.algorithm.coupling.interfaces`. It reads and writes its
fields in ``CouplingState.fields`` (``T``, ``rhok``, ``alphat``, ``G``)
and ``fluxes`` (``qr``).
"""

from __future__ import annotations

from typing import final, override

from gridfoam.algorithm.coupling.interfaces import ICoupledStage
from gridfoam.algorithm.result import StageResult
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolvePass, SolverContext
from gridfoam.equation.weighted import WeightedEquation
from gridfoam.fv.operators.ddt import old_time_levels
from gridfoam.linalg.performance import SolveRecord
from gridfoam.meta.config import BoussinesqConfig
from gridfoam.meta.config.property import RadiationConfig
from gridfoam.meta.field_names import (
    ALPHA_T,
    INCIDENT_RADIATION,
    QR,
    RHOK,
    TEMPERATURE,
    FieldName,
    K,
)
from gridfoam.physics.heat.buoyancy import density_ratio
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
        equation = TemperatureEquation(
            self.context.scheme,
            phi,
            molecular,
            eddy,
            self.heat,
            alphat=alphat,
            radiation=radiation,
        )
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
                radiation, temperature, phi, self.context, solve_pass
            )
            records.append(SolveRecord(INCIDENT_RADIATION, performance_g))

        updated_fields: dict[FieldName, CellField] = {
            TEMPERATURE: temperature,
            RHOK: density_ratio(temperature, self.heat),
        }
        updated_fluxes: dict[FieldName, FaceField] = {}
        if alphat is not None:
            updated_fields[ALPHA_T] = alphat
        if radiation is not None:
            updated_fields[INCIDENT_RADIATION] = radiation.G
            updated_fluxes[QR] = radiation.qr
        return StageResult(
            state.with_fields(updated_fields).with_fluxes(updated_fluxes),
            tuple(records),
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
