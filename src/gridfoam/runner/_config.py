"""Read and validate numerical case settings shared by runner entry points."""

from __future__ import annotations

from pathlib import Path

import torch

from gridfoam.fv.interfaces import IDiscretization
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.config.top import load_config
from gridfoam.meta.config.user_defined_eq import FieldDiffusivity
from gridfoam.meta.enums import ApplicationType, DdtScheme, RadiationModelType
from gridfoam.meta.field_names import (
    ALPHA_T,
    EPSILON,
    INCIDENT_RADIATION,
    NU,
    NU_TILDA,
    NUT,
    P_RGH,
    PRESSURE,
    TEMPERATURE,
    VELOCITY,
    VELOCITY_POTENTIAL,
    K,
)
from gridfoam.physics.turbulence.transport.registry import (
    model_info,
    solves_transport,
)
from gridfoam.utils.dimensions import (
    PhlowerDimensionTensor,
    assert_compatible,
    dimEnergyFlux,
    dimKinematicPressure,
    dimless,
    dimTemperature,
    dimTime,
    dimTurbulentDissipationRate,
    dimTurbulentKineticEnergy,
    dimVelocity,
    dimVelocityPotential,
    dimViscosity,
)

type CaseSource = str | Path | GridfoamConfig


def read_config(source: CaseSource) -> GridfoamConfig:
    """Read YAML or accept a config; embedded paths stay relative to cwd.

    Parameters
    ----------
    source : str or Path or GridfoamConfig
        YAML path, or a configuration returned unchanged.

    Returns
    -------
    GridfoamConfig
        Loaded case, with embedded paths kept relative to the working
        directory.
    """
    return source if isinstance(source, GridfoamConfig) else load_config(source)


def validate_case(config: GridfoamConfig, scheme: IDiscretization) -> None:
    """Check field shapes, dimensions and solvers of a parsed case.

    Structural rules (algorithm choice, reserved names, flux names) are
    enforced when the YAML is loaded. This pass needs the discretisation
    to detect ``localEuler`` and to look up linear solvers.

    Parameters
    ----------
    config : GridfoamConfig
        Case whose fields, equations and solvers are checked.
    scheme : IDiscretization
        Discretization used to detect ``localEuler`` time schemes.

    Raises
    ------
    ValueError
        A field shape, dimension, equation or solver requirement is not
        met.
    """
    sim, solution = config.simulator, config.simulator.fv_solution
    fields = sim.conditions
    required: dict[str, tuple[int, ...]] = {}
    transient_fields: set[str] = set()
    if sim.application is ApplicationType.INCOMPRESSIBLE_FLOW:
        properties = sim.flow_properties
        pressure = P_RGH if P_RGH in fields else PRESSURE
        required.update({VELOCITY: (3,), pressure: ()})
        transient_fields.add(VELOCITY)
        if solves_transport(properties.turbulence):
            for name in model_info(properties.turbulence).transported:
                required[name] = ()
                transient_fields.add(name)
        if properties.boussinesq is not None:
            required[TEMPERATURE] = ()
            transient_fields.add(TEMPERATURE)
        if (
            properties.radiation is not None
            and properties.radiation.model is not RadiationModelType.NONE
        ):
            solution.solver(INCIDENT_RADIATION)
        if solution.potential_flow is not None:
            solution.solver(VELOCITY_POTENTIAL)
        for name, dimension in {
            VELOCITY: dimVelocity,
            PRESSURE: dimKinematicPressure,
            P_RGH: dimKinematicPressure,
            VELOCITY_POTENTIAL: dimVelocityPotential,
            TEMPERATURE: dimTemperature,
            NU: dimViscosity,
            NUT: dimViscosity,
            NU_TILDA: dimViscosity,
            ALPHA_T: dimViscosity,
            K: dimTurbulentKineticEnergy,
            EPSILON: dimTurbulentDissipationRate,
            INCIDENT_RADIATION: dimEnergyFlux,
        }.items():
            if name in fields:
                _require_dimension(config, name, dimension)
    for spec in sim.equations:
        required[spec.field] = ()
        if isinstance(spec.diffusivity, FieldDiffusivity):
            _require_shape(config, spec.diffusivity.field, ())
            _require_dimension(config, spec.diffusivity.field, dimViscosity)
        if spec.is_transient:
            transient_fields.add(spec.field)
    for name, shape in required.items():
        _require_shape(config, name, shape)
        solution.solver(name)
    if solution.SIMPLE is None:
        for name in transient_fields:
            if scheme.ddt_scheme(name).scheme is DdtScheme.LOCAL_EULER:
                _require_shape(config, "rDeltaT", ())
                _require_dimension(config, "rDeltaT", dimless / dimTime)


def _require_dimension(
    config: GridfoamConfig, name: str, dimension: PhlowerDimensionTensor
) -> None:
    assert_compatible(
        config.simulator.conditions[name].dimension, dimension, name
    )


def _require_shape(
    config: GridfoamConfig, name: str, shape: tuple[int, ...]
) -> None:
    condition = config.simulator.conditions.get(name)
    if condition is None:
        raise ValueError(f"conditions must include {name}")
    if tuple(torch.as_tensor(condition.internal).shape) != shape:
        raise ValueError(
            f"{name}: internal value must have component shape {shape}"
        )
