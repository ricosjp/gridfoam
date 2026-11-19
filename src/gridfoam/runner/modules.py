"""Physical models a case enables, and what each asks of the runner.

The runner validates fields, allocates time histories, initialises
fields, reports residuals and assembles coupled stages without knowing
any model. Each :class:`PhysicsModule` declares its part, and
:func:`select_modules` is the one place that decides which modules a
case uses. Adding a physical model means a module here and one line in
:func:`select_modules`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, final, override

from phlower_tensor import PhlowerDimensionTensor

from gridfoam.algorithm.coupling.energy import BoussinesqEnergy
from gridfoam.algorithm.coupling.interfaces import ICoupledStage
from gridfoam.algorithm.support.wall_distance import (
    wall_distance,
    wall_patch_names,
)
from gridfoam.equation.context import SolverContext
from gridfoam.meta.config import BoussinesqConfig, GridfoamConfig
from gridfoam.meta.config.property import RadiationConfig, TurbulenceConfig
from gridfoam.meta.config.user_defined_eq import FieldDiffusivity
from gridfoam.meta.enums import (
    ApplicationType,
    EquationName,
    RadiationModelType,
)
from gridfoam.meta.field_names import (
    ALPHA_T,
    INCIDENT_RADIATION,
    NU,
    NUT,
    P_RGH,
    PHI,
    PRESSURE,
    QR,
    TEMPERATURE,
    VELOCITY,
    VELOCITY_POTENTIAL,
    FieldName,
    K,
    field_name,
)
from gridfoam.physics.heat.boussinesq import TemperatureEquation, refresh_alphat
from gridfoam.physics.heat.radiation import create_radiation_state
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.physics.turbulence.transport.factory import make_turbulence
from gridfoam.physics.turbulence.transport.registry import (
    model_info,
    solves_transport,
)
from gridfoam.utils.dimensions import (
    dimEnergyFlux,
    dimKinematicPressure,
    dimTemperature,
    dimTurbulentKineticEnergy,
    dimVelocity,
    dimVelocityPotential,
    dimViscosity,
)

if TYPE_CHECKING:
    from gridfoam.runner.simulation import Simulation


@dataclass(frozen=True)
class FieldRequirement:
    """What a module needs of one field in ``conditions``.

    Attributes
    ----------
    dimension : PhlowerDimensionTensor or None
        Dimension the field must have when the case defines it.
    shape : tuple of int or None
        Component shape of a field the case must define; ``None`` leaves
        the field optional.
    solved : bool
        ``fvSolution`` must name a solver for the field.
    transient : bool
        The field has a time derivative, so ``localEuler`` needs
        ``rDeltaT``.
    """

    dimension: PhlowerDimensionTensor | None = None
    shape: tuple[int, ...] | None = None
    solved: bool = False
    transient: bool = False

    def __or__(self, other: FieldRequirement) -> FieldRequirement:
        """Return the requirement satisfying both ``self`` and ``other``.

        Parameters
        ----------
        other : FieldRequirement
            Second requirement on the same field.

        Returns
        -------
        FieldRequirement
            Each check that either requirement asks for.
        """
        return FieldRequirement(
            self.dimension if other.dimension is None else other.dimension,
            self.shape if other.shape is None else other.shape,
            self.solved or other.solved,
            self.transient or other.transient,
        )


class IPhysicsModule(ABC):
    """One physical model of a case and its demands on the runner.

    Every method is abstract: a module states each demand, returning an
    empty value when it has none, so a forgotten one fails at
    instantiation instead of silently doing nothing.
    """

    @abstractmethod
    def fields(self) -> Mapping[FieldName, FieldRequirement]:
        """Fields the module reads or solves, with their requirements.

        Returns
        -------
        mapping of FieldName to FieldRequirement
            Checked once when the case is validated.
        """

    @abstractmethod
    def memory_equations(self) -> tuple[EquationName, ...]:
        """Equations that keep a Crank-Nicolson history across steps.

        Returns
        -------
        tuple of EquationName
            Histories the case allocates.
        """

    @abstractmethod
    def reported_fields(self) -> tuple[FieldName, ...]:
        """Fields whose residuals ``solverInfo`` reports by default.

        Returns
        -------
        tuple of FieldName
            Fields in report order.
        """

    @abstractmethod
    def initialise(self, case: Simulation) -> None:
        """Prepare the module's fields once the flow is initialised.

        Parameters
        ----------
        case : Simulation
            Case with velocity, pressure, ``phi`` and ``nu`` in place.
            Earlier modules have already run.
        """

    @abstractmethod
    def coupled_stages(
        self, context: SolverContext
    ) -> tuple[ICoupledStage, ...]:
        """Stages solved between the momentum predictor and pressure.

        Parameters
        ----------
        context : SolverContext
            Discretisation, solvers, weights and histories of the case.

        Returns
        -------
        tuple of ICoupledStage
            Stages in solve order.
        """


@final
class FlowModule(IPhysicsModule):
    """Incompressible velocity and pressure.

    Parameters
    ----------
    pressure : FieldName
        Solved pressure, ``p`` or ``p_rgh``.
    potential : bool
        The case initialises the flow with potential flow.
    """

    def __init__(self, pressure: FieldName, *, potential: bool) -> None:
        self.pressure = pressure
        self.potential = potential

    @override
    def fields(self) -> Mapping[FieldName, FieldRequirement]:
        other = PRESSURE if self.pressure == P_RGH else P_RGH
        return {
            VELOCITY: FieldRequirement(
                dimVelocity, (3,), solved=True, transient=True
            ),
            self.pressure: FieldRequirement(
                dimKinematicPressure, (), solved=True
            ),
            other: FieldRequirement(dimKinematicPressure),
            VELOCITY_POTENTIAL: FieldRequirement(
                dimVelocityPotential, solved=self.potential
            ),
            NU: FieldRequirement(dimViscosity),
        }

    @override
    def memory_equations(self) -> tuple[EquationName, ...]:
        return (EquationName.MOMENTUM,)

    @override
    def reported_fields(self) -> tuple[FieldName, ...]:
        return (VELOCITY, self.pressure)

    @override
    def initialise(self, case: Simulation) -> None:
        # The core initialises velocity, pressure and phi itself.
        return

    @override
    def coupled_stages(
        self, context: SolverContext
    ) -> tuple[ICoupledStage, ...]:
        # Momentum and pressure are the algorithm, not a coupled stage.
        return ()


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
    def memory_equations(self) -> tuple[EquationName, ...]:
        # User equations keep their histories per equation name.
        return ()

    @override
    def initialise(self, case: Simulation) -> None:
        # User fields are initialised from their conditions.
        return

    @override
    def coupled_stages(
        self, context: SolverContext
    ) -> tuple[ICoupledStage, ...]:
        # User equations run in their configured stage, not here.
        return ()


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
    def memory_equations(self) -> tuple[EquationName, ...]:
        return tuple(self.info.terms) if self.transports else ()

    @override
    def reported_fields(self) -> tuple[FieldName, ...]:
        return self.info.transported if self.transports else ()

    @override
    def initialise(self, case: Simulation) -> None:
        fields = case.fields
        distance = (
            wall_distance(case.mesh.grid, wall_patch_names(fields))
            if self.info.needs_wall_distance and self.transports
            else None
        )
        state = TurbulenceState(
            fields[NU],
            {n: fields[n] for n in self.info.transported if n in fields},
            nut=fields.get(NUT),
            wall_distance=distance,
        )
        model = make_turbulence(
            self.model, SolverContext(case.scheme, case.solution)
        )
        case.turbulence_state = model.momentum_viscosity(
            state, fields[VELOCITY], case.fluxes[PHI]
        )
        case.sync_models()

    @override
    def coupled_stages(
        self, context: SolverContext
    ) -> tuple[ICoupledStage, ...]:
        # Turbulence is corrected by the algorithm after pressure.
        return ()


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
    def memory_equations(self) -> tuple[EquationName, ...]:
        return (EquationName.TEMPERATURE,)

    @override
    def reported_fields(self) -> tuple[FieldName, ...]:
        if self.radiation is None:
            return (TEMPERATURE,)
        return (TEMPERATURE, INCIDENT_RADIATION)

    @override
    def initialise(self, case: Simulation) -> None:
        fields, phi = case.fields, case.fluxes[PHI]
        radiation = create_radiation_state(
            case.mesh.grid, self.radiation, fields.get(INCIDENT_RADIATION)
        )
        if radiation is not None:
            fields[INCIDENT_RADIATION] = radiation.G
            case.fluxes[QR] = radiation.qr
        turbulence = case.turbulence_state
        eddy = None if turbulence is None else turbulence.nut
        nu = fields[NU]
        alphat = fields.get(ALPHA_T)
        if alphat is not None:
            alphat = refresh_alphat(
                alphat, phi, nu, eddy, fields.get(K), self.heat
            )
            fields[ALPHA_T] = alphat
        fields[TEMPERATURE] = TemperatureEquation(
            case.scheme,
            phi,
            nu,
            eddy,
            self.heat,
            alphat=alphat,
            radiation=radiation,
        ).correct(fields[TEMPERATURE])

    @override
    def coupled_stages(
        self, context: SolverContext
    ) -> tuple[ICoupledStage, ...]:
        return (BoussinesqEnergy(context, self.heat, radiation=self.radiation),)


def select_modules(config: GridfoamConfig) -> tuple[IPhysicsModule, ...]:
    """Modules a case enables, in initialisation and report order.

    Parameters
    ----------
    config : GridfoamConfig
        Validated case.

    Returns
    -------
    tuple of PhysicsModule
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
