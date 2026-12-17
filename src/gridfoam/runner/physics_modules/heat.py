"""Boussinesq temperature and P1 radiation as a physics module.

:class:`HeatModule` is the one place that turns the case's heat settings
into flow-algorithm parts: the temperature stage and the buoyancy body
force.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, final, override

from gridfoam.algorithm.coupling.energy import (
    BoussinesqBuoyancy,
    BoussinesqEnergy,
)
from gridfoam.meta.enums import RadiationModelType
from gridfoam.meta.field_names import (
    ALPHA_T,
    INCIDENT_RADIATION,
    NU,
    PHI,
    QR,
    TEMPERATURE,
    FieldName,
    K,
)
from gridfoam.physics.heat.radiation import create_radiation_state
from gridfoam.physics.heat.temperature import (
    TemperatureEquation,
    refresh_alphat,
)
from gridfoam.runner.physics_modules.interfaces import (
    FieldRequirement,
    IPhysicsModule,
    ModuleSetup,
)
from gridfoam.runner.state import CaseState
from gridfoam.utils.dimensions import (
    dimEnergyFlux,
    dimTemperature,
    dimTurbulentKineticEnergy,
    dimViscosity,
)

if TYPE_CHECKING:
    from gridfoam.algorithm.coupling.interfaces import (
        IBodyForce,
        ICoupledStage,
    )
    from gridfoam.core.fields import CellField
    from gridfoam.equation.context import SolverContext
    from gridfoam.meta.config import BoussinesqConfig
    from gridfoam.meta.config.property import RadiationConfig


@final
class HeatModule(IPhysicsModule):
    """Boussinesq temperature with optional P1 radiation.

    Parameters
    ----------
    heat : BoussinesqConfig
        Temperature-equation and buoyancy settings.
    radiation : RadiationConfig or None
        P1 settings; ``None`` or model ``none`` leaves radiation off.
    """

    def __init__(
        self, heat: BoussinesqConfig, radiation: RadiationConfig | None
    ) -> None:
        self.heat = heat
        self.radiation = (
            radiation
            if radiation is not None
            and radiation.model is not RadiationModelType.NONE
            else None
        )

    @override
    def fields(self) -> Mapping[FieldName, FieldRequirement]:
        return {
            TEMPERATURE: FieldRequirement(
                dimTemperature, (), solved=True, transient=True
            ),
            ALPHA_T: FieldRequirement(dimViscosity),
            # alphatWallFunction reads k, whichever closure provides it.
            K: FieldRequirement(dimTurbulentKineticEnergy),
            INCIDENT_RADIATION: FieldRequirement(
                dimEnergyFlux, solved=self.radiation is not None
            ),
        }

    @override
    def memory_fields(self) -> tuple[FieldName, ...]:
        return (TEMPERATURE,)

    @override
    def reported_fields(self) -> tuple[FieldName, ...]:
        if self.radiation is None:
            return (TEMPERATURE,)
        return (TEMPERATURE, INCIDENT_RADIATION)

    @override
    def initialize(self, state: CaseState, setup: ModuleSetup) -> CaseState:
        fields, phi = state.fields, state.fluxes[PHI]
        radiation = create_radiation_state(
            setup.grid, self.radiation, fields.get(INCIDENT_RADIATION)
        )
        updates: dict[FieldName, CellField] = {}
        if radiation is not None:
            updates[INCIDENT_RADIATION] = radiation.G
            state = state.with_fluxes({QR: radiation.qr})
        turbulence = state.turbulence_state
        eddy = None if turbulence is None else turbulence.nut
        nu = fields[NU]
        alphat = fields.get(ALPHA_T)
        if alphat is not None:
            alphat = refresh_alphat(
                alphat, phi, nu, eddy, fields.get(K), self.heat
            )
            updates[ALPHA_T] = alphat
        updates[TEMPERATURE] = TemperatureEquation(
            setup.scheme,
            phi,
            nu,
            eddy,
            self.heat,
            alphat=alphat,
            radiation=radiation,
        ).correct(fields[TEMPERATURE])
        return state.with_fields(updates)

    @override
    def coupled_stages(
        self, context: SolverContext
    ) -> tuple[ICoupledStage, ...]:
        return (BoussinesqEnergy(context, self.heat, radiation=self.radiation),)

    @override
    def body_forces(self, context: SolverContext) -> tuple[IBodyForce, ...]:
        return (BoussinesqBuoyancy(context, self.heat),)
