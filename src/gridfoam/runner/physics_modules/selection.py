"""The one place that decides which physics modules a case uses."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gridfoam.meta.enums import ApplicationType
from gridfoam.meta.field_names import P_RGH, PRESSURE
from gridfoam.runner.physics_modules.equations import EquationsModule
from gridfoam.runner.physics_modules.flow import FlowModule
from gridfoam.runner.physics_modules.heat import HeatModule
from gridfoam.runner.physics_modules.turbulence import TurbulenceModule

if TYPE_CHECKING:
    from gridfoam.meta.config import GridfoamConfig
    from gridfoam.runner.physics_modules.interfaces import IPhysicsModule


def select_modules(config: GridfoamConfig) -> tuple[IPhysicsModule, ...]:
    """Modules a case enables, in initialisation and report order.

    Parameters
    ----------
    config : GridfoamConfig
        Validated case.

    Returns
    -------
    tuple of IPhysicsModule
        Flow, user equations, turbulence and heat as configured.
    """
    sim = config.simulator
    equations = EquationsModule(config)
    if sim.application is not ApplicationType.INCOMPRESSIBLE_FLOW:
        return (equations,)
    properties = sim.flow_properties
    modules: list[IPhysicsModule] = [
        FlowModule(
            P_RGH if P_RGH in sim.conditions else PRESSURE,
            potential=sim.fv_solution.potential_flow is not None,
        ),
        equations,
        TurbulenceModule(properties.turbulence),
    ]
    if properties.boussinesq is not None:
        modules.append(HeatModule(properties.boussinesq, properties.radiation))
    return tuple(modules)
