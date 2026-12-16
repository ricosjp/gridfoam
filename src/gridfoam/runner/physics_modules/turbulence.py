"""The configured turbulence closure as a physics module."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, final, override

from gridfoam.algorithm.support.wall_distance import (
    wall_distance,
    wall_patch_names,
)
from gridfoam.equation.context import SolverContext
from gridfoam.meta.field_names import NU, NUT, PHI, VELOCITY, FieldName
from gridfoam.physics.turbulence.factory import make_turbulence
from gridfoam.physics.turbulence.registry import (
    model_info,
    solves_transport,
)
from gridfoam.physics.turbulence.state import TurbulenceState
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
    from gridfoam.meta.config.property import TurbulenceConfig


@final
class TurbulenceModule(IPhysicsModule):
    """The configured turbulence closure and its transported fields.

    Parameters
    ----------
    model : TurbulenceConfig
        Closure from the case.
    """

    def __init__(self, model: TurbulenceConfig) -> None:
        self.model = model
        self.info = model_info(model)
        self.transports = solves_transport(model)

    @override
    def fields(self) -> Mapping[FieldName, FieldRequirement]:
        required = {NUT: FieldRequirement(dimViscosity)}
        if self.transports:
            for name in self.info.transported:
                required[name] = FieldRequirement(
                    self.info.dimensions[name], (), solved=True, transient=True
                )
        return required

    @override
    def memory_fields(self) -> tuple[FieldName, ...]:
        return self.info.transported if self.transports else ()

    @override
    def reported_fields(self) -> tuple[FieldName, ...]:
        return self.info.transported if self.transports else ()

    @override
    def initialize(self, state: CaseState, setup: ModuleSetup) -> CaseState:
        fields = state.fields
        distance = (
            wall_distance(setup.grid, wall_patch_names(fields))
            if self.info.needs_wall_distance and self.transports
            else None
        )
        turbulence = TurbulenceState(
            fields[NU],
            {n: fields[n] for n in self.info.transported if n in fields},
            nut=fields.get(NUT),
            wall_distance=distance,
        )
        model = make_turbulence(
            self.model, SolverContext(setup.scheme, setup.solution)
        )
        turbulence = model.momentum_viscosity(
            turbulence, fields[VELOCITY], state.fluxes[PHI]
        )
        return replace(state, turbulence_state=turbulence).with_models()

    @override
    def coupled_stages(
        self, context: SolverContext
    ) -> tuple[ICoupledStage, ...]:
        # Turbulence is corrected by the algorithm after pressure.
        return ()

    @override
    def body_forces(self, context: SolverContext) -> tuple[IBodyForce, ...]:
        # Turbulence acts on momentum through nu_eff only.
        return ()
