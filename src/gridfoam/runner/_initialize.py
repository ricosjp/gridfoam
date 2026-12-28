"""Initialize flow and physical models at startup or after remeshing."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from gridfoam.algorithm.factory import make_flow_algorithm
from gridfoam.algorithm.potential import potential_flow
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolverContext
from gridfoam.meta.enums import ApplicationType
from gridfoam.meta.field_names import (
    NU,
    P_RGH,
    PHI,
    PRESSURE,
    VELOCITY,
    VELOCITY_POTENTIAL,
    FieldName,
)
from gridfoam.runner.fields import initial_pressure, initialize_flow
from gridfoam.runner.physics_modules.interfaces import ModuleSetup
from gridfoam.runner.state import SimulationState

if TYPE_CHECKING:
    from gridfoam.runner.simulation import Simulation


def start_models(case: Simulation) -> Simulation:
    """Initialize a new case, starting from potential flow when configured.

    Parameters
    ----------
    case : Simulation
        Case built by :meth:`Simulation.create`.

    Returns
    -------
    Simulation
        Copy of ``case`` with initialized fields, flux, models and
        ``algorithm``.
    """
    if _equations_only(case):
        return _corrected(case)
    pressure_name = _pressure_name(case)
    fields, phi = initialize_flow(case.state.fields, pressure_name)
    config = case.config.simulator.fv_solution.potential_flow
    if config is not None:
        result = potential_flow(
            fields[VELOCITY],
            case.scheme,
            case.solution.solver(VELOCITY_POTENTIAL),
            config,
            pressure=fields[pressure_name],
            potential=fields.get(VELOCITY_POTENTIAL),
        )
        phi = result.phi.with_name(PHI)
        fields[VELOCITY] = result.velocity
        fields[VELOCITY_POTENTIAL] = result.potential
        fields[pressure_name] = initial_pressure(
            fields[pressure_name], result.velocity, result.phi
        )
    return _assemble(case, fields, phi, pressure_name, None)


def rebuild_models(
    case: Simulation, previous_nu: CellField | None = None
) -> Simulation:
    """Rebuild boundaries, flux and models after a field transfer.

    No potential-flow solve runs, so the transferred solution is kept.

    Parameters
    ----------
    case : Simulation
        Case whose fields were transferred onto its mesh's current grid.
    previous_nu : CellField, optional
        Molecular viscosity carried from the previous mesh.

    Returns
    -------
    Simulation
        Copy of ``case`` with initialized fields, flux, models and
        ``algorithm``.
    """
    if _equations_only(case):
        return _corrected(case)
    pressure_name = _pressure_name(case)
    fields, phi = initialize_flow(case.state.fields, pressure_name)
    return _assemble(case, fields, phi, pressure_name, previous_nu)


def _equations_only(case: Simulation) -> bool:
    return case.config.simulator.application is ApplicationType.EQUATIONS


def _corrected(case: Simulation) -> Simulation:
    """Correct the boundary of every field of an equations-only case."""
    state = case.state
    corrected = {
        name: correct_boundary(value) for name, value in state.fields.items()
    }
    context = SolverContext(case.scheme, case.solution)
    for module in case.modules:
        contributions = module.contributions(context)
        if contributions.stages or contributions.forces:
            raise ValueError(
                f"{type(module).__name__} requires a flow algorithm for its "
                "coupled stages or body forces in an equations-only case"
            )
    state = _initialize_modules(case, state.with_fields(corrected))
    return replace(case, state=state)


def _initialize_modules(
    case: Simulation, state: SimulationState
) -> SimulationState:
    """Initialize every accepted module once on the current grid."""
    setup = ModuleSetup(case.mesh.grid, case.scheme, case.solution)
    for module in case.modules:
        state = module.initialize(state, setup)
    return state


def _pressure_name(case: Simulation) -> FieldName:
    return P_RGH if P_RGH in case.state.fields else PRESSURE


def _assemble(
    case: Simulation,
    fields: dict[FieldName, CellField],
    phi: FaceField,
    pressure_name: FieldName,
    previous_nu: CellField | None,
) -> Simulation:
    """Add viscosity and module state, then build the flow algorithm.

    The configured algorithm is handed to the case's
    ``algorithm_factory`` when set. ``case`` is not changed.
    """
    sim = case.config.simulator
    properties = sim.flow_properties
    scheme, solution = case.scheme, case.solution
    fields[NU] = case.molecular_viscosity(fields, previous_nu)
    state = case.state.with_fields(fields).with_fluxes({PHI: phi})
    state = _initialize_modules(case, state)
    context = SolverContext(scheme, solution)
    contributions = [module.contributions(context) for module in case.modules]
    algorithm = make_flow_algorithm(
        context,
        sim.fv_solution,
        turbulence_model=properties.turbulence,
        body_forces=tuple(
            force
            for contribution in contributions
            for force in contribution.forces
        ),
        coupled=tuple(
            stage
            for contribution in contributions
            for stage in contribution.stages
        ),
    )
    case = replace(
        case, state=state, algorithm=algorithm, pressure_name=pressure_name
    )
    if case.algorithm_factory is None:
        return case
    return replace(case, algorithm=case.algorithm_factory(case))
