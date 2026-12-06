"""Initialise flow and physical models at startup or after remeshing."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from gridfoam.algorithm import make_flow_algorithm, potential_flow
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.equation.context import SolverContext
from gridfoam.meta.enums import ApplicationType
from gridfoam.meta.field_names import (
    NU,
    P_RGH,
    PHI,
    PRESSURE,
    VELOCITY,
    VELOCITY_POTENTIAL,
)
from gridfoam.runner.fields import initial_pressure, initialise_flow
from gridfoam.runner.physics_modules.interfaces import ModuleSetup

if TYPE_CHECKING:
    from gridfoam.runner.simulation import Simulation


def initialise_models(
    case: Simulation,
    *,
    potential: bool = False,
    previous_nu: CellField | None = None,
) -> Simulation:
    """Rebuild boundaries, flux and model dependencies on the current grid.

    Used both at startup and after field transfer. Potential-flow startup
    runs only when explicitly requested, so a remesh retains the solution.
    The configured algorithm is built, then handed to the case's
    ``algorithm_factory`` when set. ``case`` is not changed.

    Parameters
    ----------
    case : Simulation
        Case whose fields are rebuilt on its grid.
    potential : bool, optional
        Run potential flow when the case configures it.
    previous_nu : CellField, optional
        Molecular viscosity carried from the previous mesh.

    Returns
    -------
    Simulation
        Copy of ``case`` with initialised fields, flux, models and
        ``algorithm``.
    """
    sim = case.config.simulator
    state = case.state
    scheme, solution = case.scheme, case.solution
    if sim.application is ApplicationType.EQUATIONS:
        corrected = {
            name: correct_boundary(value)
            for name, value in state.fields.items()
        }
        return replace(case, state=state.with_fields(corrected))

    properties = sim.flow_properties
    pressure_name = P_RGH if P_RGH in state.fields else PRESSURE
    fields, phi = initialise_flow(state.fields, pressure_name)
    if potential and sim.fv_solution.potential_flow is not None:
        result = potential_flow(
            fields[VELOCITY],
            scheme,
            solution.solver(VELOCITY_POTENTIAL),
            sim.fv_solution.potential_flow,
            pressure=fields[pressure_name],
            potential=fields.get(VELOCITY_POTENTIAL),
        )
        phi = result.phi.with_name(PHI)
        fields[VELOCITY] = result.velocity
        fields[VELOCITY_POTENTIAL] = result.potential
        fields[pressure_name] = initial_pressure(
            fields[pressure_name], result.velocity, result.phi
        )
    fields[NU] = case.molecular_viscosity(fields, previous_nu)
    state = state.with_fields(fields).with_fluxes({PHI: phi})
    setup = ModuleSetup(case.mesh.grid, scheme, solution)
    for module in case.modules:
        state = module.initialise(state, setup)
    context = SolverContext(scheme, solution)
    algorithm = make_flow_algorithm(
        context,
        sim.fv_solution,
        turbulence_model=properties.turbulence,
        heat=properties.boussinesq,
        coupled=tuple(
            stage
            for module in case.modules
            for stage in module.coupled_stages(context)
        ),
    )
    case = replace(
        case, state=state, algorithm=algorithm, pressure_name=pressure_name
    )
    if case.algorithm_factory is None:
        return case
    return replace(case, algorithm=case.algorithm_factory(case))
