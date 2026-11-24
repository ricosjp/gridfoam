"""Fluxel mesh construction, motion and refinement settings."""

from __future__ import annotations

import pathlib
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

from gridfoam.meta.config.base import Bool3, Float3, Int3
from gridfoam.meta.enums import (
    CoordinateSystem,
    ImmersedBoundaryMethodType,
    MeshMotion,
)


# ---------------------------------------------------------------------------
# Mesh generation (fluxel)
# ---------------------------------------------------------------------------
class CartesianDomainConfig(BaseModel, frozen=True):
    """Axis-aligned box domain."""

    coordinate_system: Literal[CoordinateSystem.CARTESIAN]
    lower: Float3
    upper: Float3


class CylindricalDomainConfig(BaseModel, frozen=True):
    """Annular sector domain in cylindrical coordinates."""

    coordinate_system: Literal[CoordinateSystem.CYLINDRICAL]
    origin: Float3
    r_min: float
    r_max: float
    theta_start: float
    theta_extent: float
    z_min: float
    z_max: float


type DomainConfig = Annotated[
    CartesianDomainConfig | CylindricalDomainConfig,
    Field(discriminator="coordinate_system"),
]


class RefinementRegionConfig(BaseModel, frozen=True):
    """Box inside the domain that requests a finer mesh level.

    Refinement splits every direction.  In a one-cell-thick 2-D case with
    ``empty`` front and back patches the runner merges the split cells
    back into one layer, so the box must span the whole thickness.
    """

    name: str | None = None
    min: Float3
    max: Float3
    level: int = Field(ge=0)

    @model_validator(mode="after")
    def _validated_bounds(self) -> RefinementRegionConfig:
        if any(lo >= hi for lo, hi in zip(self.min, self.max, strict=True)):
            raise ValueError("refinement region min must be less than max")
        return self


class FluxelConfigBase(BaseModel, frozen=True):
    """Fluxel mesh settings shared by every IBM variant."""

    domain: DomainConfig
    root_resolution: Int3
    target_level: int
    n_leaf_refinement: int
    refinement_regions: list[RefinementRegionConfig] = Field(
        default_factory=list
    )
    mesh_path: pathlib.Path | None = None
    motion: MeshMotion = MeshMotion.STATIC
    periodic: Bool3 = (False, False, False)
    max_cells: int | None = None

    def get_refinement_regions(self) -> list[tuple[Float3, Float3, int]]:
        """Return ``(min, max, level)`` for each refinement box."""
        return [
            (region.min, region.max, region.level)
            for region in self.refinement_regions
        ]


class AxisProjectedFluxelConfig(FluxelConfigBase, frozen=True):
    """Axis-projected immersed boundary."""

    ibm_type: Literal[ImmersedBoundaryMethodType.AXIS_PROJECTED] = (
        ImmersedBoundaryMethodType.AXIS_PROJECTED
    )


class GhostCellFluxelConfig(FluxelConfigBase, frozen=True):
    """Ghost-cell IBM. ``fluid_seed_point`` must lie in the fluid."""

    ibm_type: Literal[ImmersedBoundaryMethodType.GHOST_CELL] = (
        ImmersedBoundaryMethodType.GHOST_CELL
    )
    fluid_seed_point: Float3


type FluxelConfig = Annotated[
    AxisProjectedFluxelConfig | GhostCellFluxelConfig,
    Field(discriminator="ibm_type"),
]
