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
    """Fluxel mesh settings shared by every IBM variant.

    Attributes
    ----------
    domain : DomainConfig
        Physical extent and coordinate system of the background mesh.
    root_resolution : Int3
        Number of root cells along each domain axis.
    target_level : int
        Surface refinement level before uniform subdivision.
    n_leaf_refinement : int
        Uniform subdivisions applied to each octree leaf. Three levels
        produce eight cells per axis in each leaf.
    n_cells_between_levels : int
        Neighbour layers added to each surface split and minimum width of
        intermediate levels. Zero preserves the original 2:1 balancing.
    refinement_regions : list of RefinementRegionConfig
        Boxes requesting a local refinement level before balancing.
    mesh_path : pathlib.Path or None
        STL or OBJ surface file. Omit it for a domain without immersed walls.
    motion : MeshMotion
        Use ``dynamic`` to allow remeshing between time steps.
    periodic : Bool3
        Axes that wrap across the domain, in domain coordinate order.
    max_cells : int or None
        Cell limit during generation, including balancing and final
        subdivision. ``None`` leaves the count uncapped by the user.
    """

    domain: DomainConfig
    root_resolution: Int3
    target_level: int
    n_leaf_refinement: int
    n_cells_between_levels: int = Field(default=1, ge=0, strict=True)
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
    """Build a grid with axis-projected immersed boundaries.

    Attributes
    ----------
    ibm_type : ImmersedBoundaryMethodType
        Set ``ibm_type`` to ``axis_projected`` in the YAML ``fluxel`` section.
    """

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
