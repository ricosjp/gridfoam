"""User-defined scalar equations as a physics module."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, final, override

from gridfoam.meta.config.user_defined_eq import FieldDiffusivity
from gridfoam.meta.field_names import FieldName, field_name
from gridfoam.runner.physics_modules.interfaces import (
    FieldRequirement,
    IPhysicsModule,
    ModuleContributions,
    ModuleSetup,
)
from gridfoam.runner.state import SimulationState
from gridfoam.utils.dimensions import dimViscosity

if TYPE_CHECKING:
    from gridfoam.equation.context import SolverContext
    from gridfoam.meta.config import GridfoamConfig


@final
class EquationsModule(IPhysicsModule):
    """User-defined scalar equations.

    Their histories are kept per equation name by the case itself.

    Parameters
    ----------
    config : GridfoamConfig
        Case whose ``equations`` are read.
    """

    def __init__(self, config: GridfoamConfig) -> None:
        self.specs = config.simulator.equations

    @override
    def fields(self) -> Mapping[FieldName, FieldRequirement]:
        required: dict[FieldName, FieldRequirement] = {}

        def add(name: FieldName, requirement: FieldRequirement) -> None:
            previous = required.get(name)
            required[name] = (
                requirement if previous is None else previous | requirement
            )

        # Register all unknowns in equation order before a diffusivity
        # reference can move a later field ahead in histories and reports.
        for spec in self.specs:
            add(
                field_name(spec.field),
                FieldRequirement(
                    shape=(),
                    solved=True,
                    transient=spec.is_transient,
                    memory=True,
                    reported=True,
                ),
            )

        for spec in self.specs:
            if isinstance(spec.diffusivity, FieldDiffusivity):
                add(
                    field_name(spec.diffusivity.field),
                    FieldRequirement(dimViscosity, ()),
                )
        return required

    @override
    def initialize(
        self, state: SimulationState, setup: ModuleSetup
    ) -> SimulationState:
        # User fields are initialized from their conditions.
        return state

    @override
    def contributions(self, context: SolverContext) -> ModuleContributions:
        # User equations run in their configured stage, outside the
        # pressure-velocity coupling.
        return ModuleContributions()
