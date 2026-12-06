"""Configured scalar transport equations solved around the flow algorithm."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gridfoam.equation.context import TimeLevel
from gridfoam.equation.scalar import ScalarTransportEquation
from gridfoam.equation.weighted import WeightedEquation
from gridfoam.fv.operators.ddt import old_time_levels
from gridfoam.linalg.performance import SolveRecord, SolveRecords
from gridfoam.meta.config.user_defined_eq import (
    FieldDiffusivity,
    ScalarTransportConfig,
)
from gridfoam.meta.enums import DdtScheme, EquationStage
from gridfoam.meta.field_names import field_name

if TYPE_CHECKING:
    from gridfoam.runner.simulation import Simulation

R_DELTA_T = field_name("rDeltaT")


def archive_equations(case: Simulation, dt0: float) -> None:
    """Store old levels of transient user scalars once per step.

    A Crank-Nicolson scalar also advances its history from the stored
    level, so the solves of the step only read it.
    """
    if case.steady:
        return
    for spec in case.config.simulator.equations:
        if not spec.is_transient:
            continue
        label = field_name(spec.field)
        selection = case.scheme.ddt_scheme(spec.field)
        archived = case.fields[label].store_old_time(
            dt0, levels=old_time_levels(selection.scheme)
        )
        case.fields[label] = archived
        if selection.scheme is DdtScheme.CRANK_NICOLSON:
            memory = case.history.memories[label]
            case.history = case.history.with_memories(
                {label: memory.advance(archived, selection.oc_coeff)}
            )


def solve_equations(
    case: Simulation,
    stage: EquationStage,
    dt: float,
) -> SolveRecords:
    """Solve the stage's scalar equations in YAML order.

    SIMPLE omits ``ddt``. Transient equations read ``rDeltaT`` when defined.
    Returns one solve record per equation, in order.
    """
    records: list[SolveRecord] = []
    steady = case.steady
    for spec in case.config.simulator.equations:
        if spec.stage is not stage:
            continue
        if steady:
            spec = spec.model_copy(update={"is_transient": False})
        equation = _scalar_equation(case, spec)
        label = field_name(spec.field)
        time = TimeLevel(
            None if steady or not spec.is_transient else dt,
            case.fields.get(R_DELTA_T),
            case.history,
        )
        result = WeightedEquation(equation).solve(
            case.fields[label], case.solution, time=time
        )
        case.fields[label] = result.field
        records.append(SolveRecord(result.field.name, result.performance))
    return tuple(records)


def _scalar_equation(
    case: Simulation, spec: ScalarTransportConfig
) -> ScalarTransportEquation:
    """Build one scalar equation from the current flux and diffusivity."""
    flux = None if spec.flux is None else case.fluxes[field_name(spec.flux)]
    diffusivity = spec.diffusivity
    gamma = (
        case.fields[field_name(diffusivity.field)]
        if isinstance(diffusivity, FieldDiffusivity)
        else diffusivity.value
    )
    return ScalarTransportEquation(case.scheme, spec, flux, gamma)
