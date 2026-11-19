"""Initialise flow and physical models at startup or after remeshing."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gridfoam.algorithm import make_flow_algorithm, potential_flow
from gridfoam.algorithm.coupling.iteration import default_coupled_stages
from gridfoam.algorithm.support.wall_distance import (
    wall_distance,
    wall_patch_names,
)
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.meta.enums import ApplicationType
from gridfoam.meta.field_names import (
    ALPHA_T,
    INCIDENT_RADIATION,
    NUT,
    P_RGH,
    PHI,
    PRESSURE,
    TEMPERATURE,
    VELOCITY,
    VELOCITY_POTENTIAL,
    K,
)
from gridfoam.physics.heat.boussinesq import TemperatureEquation, refresh_alphat
from gridfoam.physics.heat.radiation import create_radiation_state
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.physics.turbulence.transport.factory import make_turbulence
from gridfoam.physics.turbulence.transport.registry import (
    model_info,
    solves_transport,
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
    fields, mesh = case.fields, case.mesh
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
    model = properties.turbulence
    info = model_info(model)
    nu = case.molecular_viscosity(previous_nu)
    distance = (
        wall_distance(mesh.grid, wall_patch_names(fields))
        if info.needs_wall_distance and solves_transport(model)
        else None
    )
    transported = {
        name: fields[name] for name in info.transported if name in fields
    }
    state = TurbulenceState(
        nu,
        transported,
        nut=fields.get(NUT),
        wall_distance=distance,
    )
    turbulence_state = make_turbulence(
        model, scheme, solution
    ).momentum_viscosity(state, fields[VELOCITY], case.fluxes[PHI])
    case.turbulence_state = turbulence_state
    case.radiation = create_radiation_state(
        mesh.grid, properties.radiation, fields.get(INCIDENT_RADIATION)
    )
    case.sync_models()
    heat = properties.boussinesq
    if heat is not None:
        eddy = turbulence_state.nut
        alphat = fields.get(ALPHA_T)
        if alphat is not None:
            alphat = refresh_alphat(
                alphat, case.fluxes[PHI], nu, eddy, fields.get(K), heat
            )
            fields[ALPHA_T] = alphat
        fields[TEMPERATURE] = TemperatureEquation(
            scheme,
            case.fluxes[PHI],
            nu,
            eddy,
            heat,
            alphat=alphat,
            radiation=case.radiation,
        ).correct(fields[TEMPERATURE])
    fv = sim.fv_solution
    case.algorithm = make_flow_algorithm(
        scheme,
        solution,
        fv,
        turbulence_model=model,
        heat=heat,
        coupled=default_coupled_stages(
            scheme,
            solution,
            heat,
            radiation=properties.radiation,
            memories=memories,
        ),
        memories=memories,
    )
