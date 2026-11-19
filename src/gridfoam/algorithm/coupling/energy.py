"""Temperature and radiation solved within a pressure–velocity step.

:class:`BoussinesqEnergy` and :class:`NoEnergy` implement the energy
stage of :mod:`gridfoam.algorithm.coupling.interfaces`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import override

from torch import Tensor

from gridfoam.algorithm.coupling.interfaces import IEnergyStage
from gridfoam.algorithm.result import SolveRecord
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.core.fields import CellField, FaceField
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.config import BoussinesqConfig
from gridfoam.meta.enums import EquationName, SolverGradMode
from gridfoam.meta.field_names import (
    ALPHA_T,
    INCIDENT_RADIATION,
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
from gridfoam.physics.heat.radiation import RadiationState, correct_radiation
from gridfoam.physics.turbulence.state import TurbulenceState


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
    fields: dict[FieldName, CellField] | None,
    records: list[SolveRecord],
    *,
    dt: float | None,
    r_delta_t: Tensor | CellField | None,
    memory: CrankNicolsonMemory | None,
    final: bool,
    grad_mode: SolverGradMode,
) -> tuple[CellField, RadiationState | None]:
    """Solve temperature and radiation, then write them into ``fields``.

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
    fields : dict of FieldName to CellField, or None
        Case fields updated with ``T``, ``rhok``, ``alphat`` and ``G``.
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
    temperature : CellField
        Solved temperature.
    radiation : RadiationState or None
        Updated P1 state, or the absent state that was passed.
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
    # Publish T, the density ratio and radiation for later stages.
    if fields is not None:
        fields[TEMPERATURE] = temperature
        fields[RHOK] = density_ratio(temperature, heat)
        if alphat is not None:
            fields[ALPHA_T] = alphat
        if radiation is not None:
            fields[INCIDENT_RADIATION] = radiation.G
    return temperature, radiation


class NoEnergy(IEnergyStage):
    """Energy stage of isothermal flow; the state passes unchanged."""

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
        return state


class BoussinesqEnergy(IEnergyStage):
    """Boussinesq temperature followed by optional P1 radiation.

    A state without temperature passes unchanged.

    Parameters
    ----------
    scheme : IDiscretization
        Discretisation of the heat and radiation equations.
    solution : ISolverProvider
        Linear solvers and relaxation factors.
    heat : BoussinesqConfig
        Temperature-equation settings.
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
        operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
        memory: CrankNicolsonMemory | None = None,
    ) -> None:
        self.scheme = scheme
        self.solution = solution
        self.heat = heat
        self.operators = {} if operators is None else operators
        self.memory = memory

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
        if state.temperature is None:
            return state
        temperature, radiation = solve_heat(
            state.temperature,
            state.phi,
            state.nu_eff,
            state.turbulence_state,
            self.heat,
            state.radiation,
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
        return replace(state, temperature=temperature, radiation=radiation)
