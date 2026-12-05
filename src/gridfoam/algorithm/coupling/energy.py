"""Temperature and radiation solved within a pressure–velocity step.

:class:`BoussinesqEnergy` is the heat stage of
:mod:`gridfoam.algorithm.coupling.interfaces`. It reads and writes its
fields in ``CouplingState.fields`` (``T``, ``rhok``, ``alphat``, ``G``)
and ``fluxes`` (``qr``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import final, override

from gridfoam.algorithm.coupling.interfaces import ICoupledStage
from gridfoam.algorithm.result import StageResult
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolvePass, SolverContext
from gridfoam.equation.weighted import WeightedEquation
from gridfoam.fv.operators.ddt import old_time_levels
from gridfoam.linalg.performance import SolveRecord, SolveRecords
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


@dataclass(frozen=True)
class HeatResult:
    """Fields one heat solve produced.

    Attributes
    ----------
    temperature : CellField
        Solved temperature.
    radiation : RadiationState or None
        Updated P1 state, or ``None`` without radiation.
    alphat : CellField or None
        Refreshed turbulent thermal diffusivity, when the case has one.
    records : tuple of SolveRecord
        Temperature solve, then the radiation solve when present.
    """

    temperature: CellField
    radiation: RadiationState | None
    alphat: CellField | None
    records: SolveRecords


def solve_heat(
    state: CouplingState,
    heat: BoussinesqConfig,
    radiation: RadiationState | None,
    context: SolverContext,
    time: StepTime,
    solve_pass: SolvePass,
) -> HeatResult:
    """Solve temperature, then radiation, on the predicted flux.

    Parameters
    ----------
    state : CouplingState
        Temperature ``T`` in ``fields``, the convecting flux, and the
        viscosities: the turbulence state supplies molecular viscosity,
        ``nut`` and ``k`` when present, else laminar flow uses
        ``nu_eff`` as the molecular value. ``alphat`` and ``k`` are also
        read from ``fields`` when present.
    heat : BoussinesqConfig
        Temperature-equation settings.
    radiation : RadiationState or None
        P1 state. Omitted radiation skips that solve.
    context : SolverContext
        Discretisation, solvers, term weights and the temperature history.
    time : StepTime
        Step widths; a steady driver passes ``dt=None``.
    solve_pass : SolvePass
        ``Final`` entries and the differentiation of the solves.

    Returns
    -------
    HeatResult
        Temperature, radiation, ``alphat`` and the solve records.
    """
    phi, fields, turbulence = state.phi, state.fields, state.turbulence_state
    molecular = state.nu_eff if turbulence is None else turbulence.nu
    eddy = None if turbulence is None else turbulence.nut
    alphat = fields.get(ALPHA_T)
    k = turbulence.get(K) if turbulence is not None else None
    if k is None:
        k = fields.get(K)
    # Wall alphat from nu, nut and k, using the flux of this stage.
    if alphat is not None:
        alphat = refresh_alphat(alphat, phi, molecular, eddy, k, heat)
    equation = TemperatureEquation(
        context.scheme,
        phi,
        molecular,
        eddy,
        heat,
        alphat=alphat,
        radiation=radiation,
    )
    solved = WeightedEquation(equation, context.operators).solve(
        fields[TEMPERATURE],
        context.solution,
        solve_pass,
        dt=time.dt,
        r_delta_t=time.r_delta_t,
        memory=context.memory(EquationName.TEMPERATURE),
    )
    temperature = solved.field
    records = [SolveRecord(TEMPERATURE, solved.performance)]
    if radiation is not None:
        radiation, performance_g = correct_radiation(
            radiation, temperature, phi, context, solve_pass
        )
        records.append(SolveRecord(INCIDENT_RADIATION, performance_g))
    return HeatResult(temperature, radiation, alphat, tuple(records))


@final
class BoussinesqEnergy(ICoupledStage):
    """Boussinesq temperature followed by optional P1 radiation.

    A state without ``T`` in its fields passes unchanged.

    Parameters
    ----------
    context : SolverContext
        Discretisation, solvers, term weights and the temperature history.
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
        scheme = self.context.scheme
        levels = old_time_levels(scheme.ddt_scheme(TEMPERATURE).scheme)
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
        result = solve_heat(
            state,
            self.heat,
            self._radiation_state(state, temperature),
            self.context,
            time,
            solve_pass,
        )
        temperature = result.temperature
        fields: dict[FieldName, CellField] = {
            TEMPERATURE: temperature,
            RHOK: density_ratio(temperature, self.heat),
        }
        fluxes: dict[FieldName, FaceField] = {}
        if result.alphat is not None:
            fields[ALPHA_T] = result.alphat
        if result.radiation is not None:
            fields[INCIDENT_RADIATION] = result.radiation.G
            fluxes[QR] = result.radiation.qr
        return StageResult(
            state.with_fields(fields).with_fluxes(fluxes), result.records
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
