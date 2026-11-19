"""Temperature and radiation solved within a pressure–velocity step.

:class:`BoussinesqEnergy` is the heat stage of
:mod:`gridfoam.algorithm.coupling.interfaces`. It reads and writes its
fields in ``CouplingState.fields`` (``T``, ``rhok``, ``alphat``, ``G``)
and ``fluxes`` (``qr``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import override

from torch import Tensor

from gridfoam.algorithm.coupling.interfaces import ICoupledStage
from gridfoam.algorithm.result import SolveRecord
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.core.fields import CellField, FaceField
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.ddt import CrankNicolsonMemory, old_time_levels
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.config import BoussinesqConfig
from gridfoam.meta.config.property import RadiationConfig
from gridfoam.meta.enums import EquationName, SolverGradMode
from gridfoam.meta.field_names import (
    ALPHA_T,
    INCIDENT_RADIATION,
    QR,
    RHOK,
    TEMPERATURE,
    FieldName,
    K,
)
from gridfoam.meta.term_names import TermName
from gridfoam.physics.heat.boussinesq import (
    TemperatureEquation,
    density_ratio,
    refresh_alphat,
)
from gridfoam.physics.heat.radiation import (
    RadiationState,
    correct_radiation,
    create_radiation_state,
)
from gridfoam.physics.turbulence.state import TurbulenceState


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
    """

    temperature: CellField
    radiation: RadiationState | None
    alphat: CellField | None


def solve_heat(
    temperature: CellField,
    phi: FaceField,
    nu_eff: CellField | float,
    turbulence_state: TurbulenceState | None,
    heat: BoussinesqConfig,
    radiation: RadiationState | None,
    scheme: IDiscretization,
    solution: ISolverProvider,
    operators: Mapping[tuple[EquationName, TermName], Tensor],
    fields: Mapping[FieldName, CellField] | None,
    records: list[SolveRecord],
    *,
    dt: float | None,
    r_delta_t: Tensor | CellField | None,
    memory: CrankNicolsonMemory | None,
    final: bool,
    grad_mode: SolverGradMode,
) -> HeatResult:
    """Solve temperature, then radiation, on the predicted flux.

    Parameters
    ----------
    temperature : CellField
        Temperature unknown.
    phi : FaceField
        Convecting flux.
    nu_eff : CellField or float
        Momentum viscosity. Laminar flow uses it as the molecular value.
    turbulence_state : TurbulenceState or None
        Supplies molecular viscosity, ``nut`` and ``k`` when present.
    heat : BoussinesqConfig
        Temperature-equation settings.
    radiation : RadiationState or None
        P1 state. Omitted radiation skips that solve.
    scheme : IDiscretization
        Discretisation of the heat and radiation equations.
    solution : ISolverProvider
        Linear solvers for those equations.
    operators : mapping
        Term weights.
    fields : mapping of FieldName to CellField, or None
        Other fields; ``alphat`` and ``k`` are read from it when present.
    records : list of SolveRecord
        Linear solves are appended here.
    dt : float or None
        Time-step width. A steady driver passes ``None``.
    r_delta_t : Tensor or CellField or None
        Reciprocal local time step for ``localEuler``.
    memory : CrankNicolsonMemory or None
        Crank–Nicolson history of the temperature equation.
    final : bool
        Select ``Final`` solver and relaxation entries.
    grad_mode : SolverGradMode
        Adjoint or unrolled linear solve.

    Returns
    -------
    HeatResult
        Temperature, radiation and ``alphat`` after the solve.
    """
    molecular = nu_eff if turbulence_state is None else turbulence_state.nu
    eddy = None if turbulence_state is None else turbulence_state.nut
    alphat = None if fields is None else fields.get(ALPHA_T)
    k = turbulence_state.get(K) if turbulence_state is not None else None
    if k is None and fields is not None:
        k = fields.get(K)
    # Wall alphat from nu, nut and k, using the flux of this stage.
    if alphat is not None:
        alphat = refresh_alphat(alphat, phi, molecular, eddy, k, heat)
    equation = TemperatureEquation(
        scheme,
        phi,
        molecular,
        eddy,
        heat,
        operators=operators,
        alphat=alphat,
        radiation=radiation,
    )
    solved = equation.solve(
        temperature,
        solution,
        dt=dt,
        r_delta_t=r_delta_t,
        memory=memory,
        final=final,
        grad_mode=grad_mode,
    )
    temperature = solved.field
    records.append(SolveRecord(TEMPERATURE, solved.performance))
    if radiation is not None:
        radiation, performance_g = correct_radiation(
            radiation,
            temperature,
            scheme,
            solution,
            phi,
            final=final,
            operators=operators,
            grad_mode=grad_mode,
        )
        records.append(SolveRecord(INCIDENT_RADIATION, performance_g))
    return HeatResult(temperature, radiation, alphat)


class BoussinesqEnergy(ICoupledStage):
    """Boussinesq temperature followed by optional P1 radiation.

    A state without ``T`` in its fields passes unchanged.

    Parameters
    ----------
    scheme : IDiscretization
        Discretisation of the heat and radiation equations.
    solution : ISolverProvider
        Linear solvers and relaxation factors.
    heat : BoussinesqConfig
        Temperature-equation settings.
    radiation : RadiationConfig, optional
        P1 settings; ``None`` or model ``none`` leaves radiation off.
    operators : mapping, optional
        Weights keyed by ``(equation name, term name)``.
    memory : CrankNicolsonMemory, optional
        Crank-Nicolson history of the temperature equation.
    """

    def __init__(
        self,
        scheme: IDiscretization,
        solution: ISolverProvider,
        heat: BoussinesqConfig,
        *,
        radiation: RadiationConfig | None = None,
        operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
        memory: CrankNicolsonMemory | None = None,
    ) -> None:
        self.scheme = scheme
        self.solution = solution
        self.heat = heat
        self.radiation = radiation
        self.operators = {} if operators is None else operators
        self.memory = memory

    @override
    def archive(self, state: CouplingState, time: StepTime) -> CouplingState:
        temperature = state.fields.get(TEMPERATURE)
        if temperature is None:
            return state
        _, dt0 = time.require_transient()
        levels = old_time_levels(self.scheme.ddt_scheme(TEMPERATURE).scheme)
        return state.with_fields(
            {TEMPERATURE: temperature.store_old_time(dt0, levels=levels)}
        )

    @override
    def solve(
        self,
        state: CouplingState,
        time: StepTime,
        records: list[SolveRecord],
        *,
        final: bool,
        grad_mode: SolverGradMode,
    ) -> CouplingState:
        temperature = state.fields.get(TEMPERATURE)
        if temperature is None:
            return state
        result = solve_heat(
            temperature,
            state.phi,
            state.nu_eff,
            state.turbulence_state,
            self.heat,
            self._radiation_state(state, temperature),
            self.scheme,
            self.solution,
            self.operators,
            state.fields,
            records,
            dt=time.dt,
            r_delta_t=time.r_delta_t,
            memory=self.memory,
            final=final,
            grad_mode=grad_mode,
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
        return state.with_fields(fields).with_fluxes(fluxes)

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
