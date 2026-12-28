"""Incompressible velocity and pressure as a physics module."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, final, override

from gridfoam.meta.field_names import (
    NU,
    P_RGH,
    PRESSURE,
    VELOCITY,
    VELOCITY_POTENTIAL,
    FieldName,
)
from gridfoam.runner.physics_modules.interfaces import (
    FieldRequirement,
    IPhysicsModule,
    ModuleContributions,
    ModuleSetup,
)
from gridfoam.runner.state import SimulationState
from gridfoam.utils.dimensions import (
    dimKinematicPressure,
    dimVelocity,
    dimVelocityPotential,
    dimViscosity,
)

if TYPE_CHECKING:
    from gridfoam.equation.context import SolverContext


@final
class FlowModule(IPhysicsModule):
    """Incompressible velocity and pressure.

    Parameters
    ----------
    pressure : FieldName
        Solved pressure, ``p`` or ``p_rgh``.
    potential : bool
        The case initializes the flow with potential flow.
    """

    def __init__(self, pressure: FieldName, *, potential: bool) -> None:
        self.pressure = pressure
        self.potential = potential

    @override
    def fields(self) -> Mapping[FieldName, FieldRequirement]:
        other = PRESSURE if self.pressure == P_RGH else P_RGH
        return {
            VELOCITY: FieldRequirement(
                dimVelocity,
                (3,),
                solved=True,
                transient=True,
                memory=True,
                reported=True,
            ),
            self.pressure: FieldRequirement(
                dimKinematicPressure, (), solved=True, reported=True
            ),
            other: FieldRequirement(dimKinematicPressure),
            VELOCITY_POTENTIAL: FieldRequirement(
                dimVelocityPotential, solved=self.potential
            ),
            NU: FieldRequirement(dimViscosity),
        }

    @override
    def initialize(
        self, state: SimulationState, setup: ModuleSetup
    ) -> SimulationState:
        # The core initializes velocity, pressure and phi itself.
        return state

    @override
    def contributions(self, context: SolverContext) -> ModuleContributions:
        # Momentum and pressure are the algorithm itself.
        return ModuleContributions()
