"""Initialise flow and physical models at startup or after remeshing."""

from __future__ import annotations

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

if TYPE_CHECKING:
    from gridfoam.runner.simulation import Simulation


def initialise_models(
    case: Simulation,
    *,
    potential: bool = False,
    previous_nu: CellField | None = None,
) -> None:
    """Rebuild boundaries, flux and model dependencies on the current grid.

    Used both at startup and after field transfer. Potential-flow startup
    runs only when explicitly requested, so a remesh retains the solution.

    Parameters
    ----------
    case : Simulation
        Case whose fields, flux and models are rebuilt on its grid.
    potential : bool, optional
        Run potential flow when the case configures it.
    previous_nu : CellField, optional
        Molecular viscosity carried from the previous mesh.
    """
    sim = case.config.simulator
    fields = case.fields
    scheme, solution, memories = case.scheme, case.solution, case.memories
    if sim.application is ApplicationType.EQUATIONS:
        case.fields = {
            name: correct_boundary(value) for name, value in fields.items()
        }
        return

    properties = sim.flow_properties
    pressure_name = P_RGH if P_RGH in fields else PRESSURE
    case.pressure_name = pressure_name
    case.fluxes[PHI] = initialise_flow(fields, pressure_name)
    if potential and sim.fv_solution.potential_flow is not None:
        result = potential_flow(
            fields[VELOCITY],
            scheme,
            solution.solver(VELOCITY_POTENTIAL),
            sim.fv_solution.potential_flow,
            pressure=fields[pressure_name],
            potential=fields.get(VELOCITY_POTENTIAL),
        )
        fields[VELOCITY] = result.velocity
        fields[VELOCITY_POTENTIAL] = result.potential
        case.fluxes[PHI] = result.phi.with_name(PHI)
        fields[pressure_name] = initial_pressure(
            fields[pressure_name], result.velocity, result.phi
        )
    fields[NU] = case.molecular_viscosity(previous_nu)
    for module in case.modules:
        module.initialise(case)
    fv = sim.fv_solution
    context = SolverContext(scheme, solution, memories=memories)
    case.algorithm = make_flow_algorithm(
        context,
        fv,
        turbulence_model=properties.turbulence,
        heat=properties.boussinesq,
        coupled=tuple(
            stage
            for module in case.modules
            for stage in module.coupled_stages(context)
        ),
    )
