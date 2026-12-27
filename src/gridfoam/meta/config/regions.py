"""Declarative spatial statistics; tensor masks belong to the Python API."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import Discriminator, Field, Tag, model_validator

from gridfoam.meta.config.base import Float3, OpenFoamModel
from gridfoam.meta.enums import RegionOperation, RegionType


class BoxRegionConfig(OpenFoamModel, extra="forbid"):
    """Select centers inside a closed box in world coordinates."""

    type: Literal[RegionType.BOX] = RegionType.BOX
    lower: Float3
    upper: Float3

    @model_validator(mode="after")
    def _bounds(self) -> BoxRegionConfig:
        validate_box_bounds(self.lower, self.upper)
        return self


def validate_box_bounds(lower: Float3, upper: Float3) -> None:
    """Require a finite box with positive extent along every axis."""
    if not all(math.isfinite(v) for v in (*lower, *upper)):
        raise ValueError("box bounds must be finite")
    if any(a >= b for a, b in zip(lower, upper, strict=True)):
        raise ValueError("box lower bounds must be below upper bounds")


type RegionName = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]


def _region_kind(value: object) -> str:
    """Tag a region as a named Python region or a box mapping."""
    return "name" if isinstance(value, str) else "box"


class RegionQueryConfig(OpenFoamModel, extra="forbid"):
    """Reduce a cell field over a region (mean, min, max, or integral).

    ``region`` is a box, or the name of a region the runner was given
    from Python.
    """

    field: str = Field(min_length=1)
    region: Annotated[
        Annotated[BoxRegionConfig, Tag("box")]
        | Annotated[RegionName, Tag("name")],
        Discriminator(_region_kind),
    ]
    operation: RegionOperation = RegionOperation.MEAN
    component: int | None = Field(default=None, ge=0, strict=True)
    magnitude: bool = False

    @model_validator(mode="after")
    def _vector_option(self) -> RegionQueryConfig:
        if self.component is not None and self.magnitude:
            raise ValueError("choose either component or magnitude, not both")
        return self


class RegionStatisticsConfig(OpenFoamModel, extra="forbid"):
    """Named queries written together to regions.csv at a step interval."""

    queries: dict[
        Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")],
        RegionQueryConfig,
    ] = Field(min_length=1)
    write_interval: int = Field(default=1, ge=1, alias="writeInterval")

    @model_validator(mode="after")
    def _names(self) -> RegionStatisticsConfig:
        if "time" in self.queries:
            raise ValueError(
                "query name 'time' is reserved for the CSV time column"
            )
        return self
