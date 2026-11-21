"""User-defined scalar transport equations and their execution stages."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, field_validator

from gridfoam.meta.config.base import OpenFoamModel
from gridfoam.meta.enums import DiffusivityType, EquationStage, EquationType


class ConstantDiffusivity(OpenFoamModel, frozen=True):
    """Uniform scalar diffusivity."""

    type: Literal[DiffusivityType.CONSTANT] = DiffusivityType.CONSTANT
    value: float


class FieldDiffusivity(OpenFoamModel, frozen=True):
    """Diffusivity taken from a scalar cell field."""

    type: Literal[DiffusivityType.FIELD] = DiffusivityType.FIELD
    field: str


type DiffusivityConfig = Annotated[
    ConstantDiffusivity | FieldDiffusivity, Field(discriminator="type")
]


class ScalarTransportConfig(OpenFoamModel, frozen=True):
    """Scalar ``ddt + div(flux, psi) - laplacian(gamma, psi) = Su``.

    ``name`` identifies the equation in operator weights. ``field`` names
    the unknown and its boundary, discretisation and solver settings.
    Both are explicit; neither name is inferred from the other.

    ``is_transient`` includes ``ddt`` on a time step; SIMPLE omits it.
    ``flux`` names the convecting face flux, and ``null`` drops the
    convection term (pure diffusion).  ``stage`` selects the slot inside
    the solver step.
    """

    name: str
    field: str
    type: Literal[EquationType.SCALAR_TRANSPORT] = EquationType.SCALAR_TRANSPORT
    stage: EquationStage = EquationStage.AFTER_PRESSURE
    is_transient: bool = True
    flux: str | None = "phi"
    diffusivity: DiffusivityConfig
    source: float = 0.0

    @field_validator("flux")
    @classmethod
    def _known_flux(cls, value: str | None) -> str | None:
        if value not in (None, "phi"):
            raise ValueError(f"unknown flux {value}")
        return value


type EquationConfig = Annotated[
    ScalarTransportConfig, Field(discriminator="type")
]
