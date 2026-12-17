"""User-defined scalar equations as a physics module."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, final, override

from gridfoam.meta.config.user_defined_eq import FieldDiffusivity
from gridfoam.meta.field_names import FieldName, field_name
from gridfoam.runner.physics_modules.interfaces import (
    FieldRequirement,
    IPhysicsModule,
    ModuleSetup,
)
from gridfoam.runner.state import CaseState
from gridfoam.utils.dimensions import dimViscosity

if TYPE_CHECKING:
    from gridfoam.algorithm.coupling.interfaces import (
        IBodyForce,
        ICoupledStage,
    )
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

        for spec in self.specs:
            add(
                field_name(spec.field),
                FieldRequirement(
                    shape=(), solved=True, transient=spec.is_transient
                ),
            )
            if isinstance(spec.diffusivity, FieldDiffusivity):
                add(
                    field_name(spec.diffusivity.field),
                    FieldRequirement(dimViscosity, ()),
                )
        return required

    @override
    def reported_fields(self) -> tuple[FieldName, ...]:
        return tuple(field_name(spec.field) for spec in self.specs)

    @override
    def memory_fields(self) -> tuple[FieldName, ...]:
        return tuple(field_name(spec.field) for spec in self.specs)

    @override
    def initialize(self, state: CaseState, setup: ModuleSetup) -> CaseState:
        # User fields are initialized from their conditions.
        return state

    @override
    def coupled_stages(
        self, context: SolverContext
    ) -> tuple[ICoupledStage, ...]:
        # User equations run in their configured stage, not here.
        return ()

    @override
    def body_forces(self, context: SolverContext) -> tuple[IBodyForce, ...]:
        # User scalars do not act on momentum.
        return ()
