"""Top-level case configuration and cross-field validation."""

from __future__ import annotations

import pathlib

import torch
import yaml
from pydantic import BaseModel, Field, model_validator

from gridfoam.meta.config.base import OpenFoamModel
from gridfoam.meta.config.condition import ConditionConfig
from gridfoam.meta.config.control import ControlConfig
from gridfoam.meta.config.fvschemes import FvSchemesConfig
from gridfoam.meta.config.fvsolution import FvSolutionConfig
from gridfoam.meta.config.mesh import FluxelConfig
from gridfoam.meta.config.post_process import PostProcessingConfig
from gridfoam.meta.config.property import PropertiesConfig, active_radiation
from gridfoam.meta.config.user_defined_eq import EquationConfig
from gridfoam.meta.enums import (
    ApplicationType,
    DeviceType,
    EquationName,
)
from gridfoam.meta.field_names import FLOW_UNKNOWNS, TEMPERATURE


class SimulatorConfig(OpenFoamModel, frozen=True):
    """Case settings below ``simulator``.

    ``application`` selects the solver.  ``properties`` describes the
    flow and is required only by ``incompressibleFlow``.
    """

    application: ApplicationType = ApplicationType.INCOMPRESSIBLE_FLOW
    control: ControlConfig
    fv_schemes: FvSchemesConfig = Field(
        default_factory=FvSchemesConfig, alias="fvSchemes"
    )
    fv_solution: FvSolutionConfig = Field(alias="fvSolution")
    conditions: dict[str, ConditionConfig]
    equations: list[EquationConfig] = Field(default_factory=list)
    properties: PropertiesConfig | None = None
    post_processing: PostProcessingConfig | None = None
    device: DeviceType = DeviceType.CPU

    @model_validator(mode="after")
    def _validated_case(self) -> SimulatorConfig:
        names: set[str] = set()
        fields: set[str] = set()
        for equation in self.equations:
            if equation.name in names:
                raise ValueError(f"equation {equation.name} is repeated")
            names.add(equation.name)
            if equation.field in fields:
                raise ValueError(f"multiple equations solve {equation.field}")
            fields.add(equation.field)
            if equation.field not in self.conditions:
                raise ValueError(
                    f"equation {equation.name} needs cell field "
                    + equation.field
                )
        match self.application:
            case ApplicationType.INCOMPRESSIBLE_FLOW:
                self._validate_flow()
            case ApplicationType.EQUATIONS:
                self._validate_equations()
        return self

    def _validate_flow(self) -> None:
        if self.properties is None:
            raise ValueError("incompressibleFlow requires properties")
        solution = self.fv_solution
        if solution.algorithm is None:
            raise ValueError(
                "incompressibleFlow requires exactly one of "
                "SIMPLE, PISO or PIMPLE"
            )
        if solution.steady:
            self._validate_steady_schedule()
        if self.properties.boussinesq is not None:
            if TEMPERATURE not in self.conditions:
                raise ValueError("boussinesq requires a scalar cell field T")
        elif active_radiation(self.properties.radiation) is not None:
            raise ValueError("radiation requires boussinesq heat transport")
        self._validate_flow_equations()

    def _validate_flow_equations(self) -> None:
        """User equations must leave the flow stages and unknowns intact."""
        reserved_names = {name.value for name in EquationName}
        for equation in self.equations:
            if equation.name in reserved_names:
                raise ValueError(
                    f"equation name {equation.name} is reserved by flow"
                )
            if equation.field in FLOW_UNKNOWNS:
                raise ValueError(
                    f"equation {equation.name} replaces flow field "
                    + equation.field
                )

    def _validate_steady_schedule(self) -> None:
        """Check that SIMPLE counts time and writes in whole iterations."""
        control = self.control
        if control.delta_t != 1.0 or not control.end_time.is_integer():
            raise ValueError(
                "a steady algorithm (SIMPLE) requires deltaT=1.0 and "
                "integer endTime"
            )
        if control.adjust_time_step:
            raise ValueError(
                "SIMPLE uses iteration counts and cannot adjust deltaT"
            )
        if not control.write_interval.is_integer():
            raise ValueError(
                "SIMPLE writeInterval must be an integer iteration count"
            )

    def _validate_equations(self) -> None:
        solution = self.fv_solution
        if not self.equations:
            raise ValueError("the equations application needs an equation")
        if solution.algorithm is not None:
            raise ValueError(
                "the equations application has no pressure-velocity algorithm"
            )
        if solution.potential_flow is not None:
            raise ValueError(
                "potentialFlow needs the incompressibleFlow application"
            )
        self._validate_without_flux()

    def _validate_without_flux(self) -> None:
        """Reject time controls, reports and equations that read flow fluxes."""
        if self.control.adjust_time_step:
            raise ValueError(
                "adjustTimeStep needs a flux for the Courant number"
            )
        post = self.post_processing
        if post is not None and (
            post.force_coeff is not None or post.continuity_error is not None
        ):
            raise ValueError(
                "forceCoeff and continuityError need the incompressibleFlow "
                + "application"
            )
        for equation in self.equations:
            if equation.flux is not None:
                raise ValueError(
                    f"equation {equation.name} reads flux {equation.flux!r}, "
                    + "but the equations application has no flux"
                )

    @property
    def dtype(self) -> torch.dtype:
        """Torch dtype selected by ``control.precision``."""
        return self.control.precision.to_torch()

    @property
    def torch_device(self) -> torch.device:
        """Torch device selected by ``simulator.device``."""
        return self.device.to_torch()

    @property
    def flow_properties(self) -> PropertiesConfig:
        """Transport / turbulence / heat properties; raises if unset."""
        if self.properties is None:
            raise ValueError("this case has no flow properties")
        return self.properties


class GridfoamConfig(BaseModel, frozen=True):
    """Parsed case: the simulator dictionary and the Fluxel mesh."""

    simulator: SimulatorConfig
    fluxel: FluxelConfig


def load_config(path: str | pathlib.Path) -> GridfoamConfig:
    """Parse a YAML case file into a ``GridfoamConfig``.

    Parameters
    ----------
    path : str or pathlib.Path
        YAML case file.

    Returns
    -------
    GridfoamConfig
        Parsed simulator dictionary and Fluxel mesh.
    """
    with open(path) as stream:
        return GridfoamConfig.model_validate(yaml.safe_load(stream))
