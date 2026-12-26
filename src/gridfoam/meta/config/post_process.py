"""Force, diagnostic and regional-statistics output settings."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

from gridfoam.meta.config.base import Float3, OpenFoamModel
from gridfoam.meta.config.patch_name import PatchEntry
from gridfoam.meta.config.regions import RegionStatisticsConfig
from gridfoam.meta.enums import ForceCoordMode


# ---------------------------------------------------------------------------
# ForceCoeff configuration
# ---------------------------------------------------------------------------
class DragLiftCoord(BaseModel, frozen=True, extra="forbid"):
    """Drag and lift directions of a force-coefficient report."""

    mode: Literal[ForceCoordMode.DRAG_LIFT]
    drag_dir: Float3
    lift_dir: Float3
    center_of_rotation: Float3


class DragPitchCoord(BaseModel, frozen=True, extra="forbid"):
    """Drag direction and pitch axis of a force-coefficient report."""

    mode: Literal[ForceCoordMode.DRAG_PITCH]
    drag_dir: Float3
    pitch_axis: Float3
    center_of_rotation: Float3


type ForceCoord = Annotated[
    DragLiftCoord | DragPitchCoord, Field(discriminator="mode")
]


class ForceCoeffConfig(OpenFoamModel, frozen=True):
    """Force and moment coefficients on selected patches."""

    local_coord: ForceCoord
    patches: list[PatchEntry]
    rho: float = Field(gt=0, allow_inf_nan=False)
    mag_u_ref: float = Field(alias="magUInf", gt=0, allow_inf_nan=False)
    a_ref: float = Field(alias="Aref", gt=0, allow_inf_nan=False)
    l_ref: float = Field(alias="lRef", gt=0, allow_inf_nan=False)
    write_interval: int = Field(default=1, ge=1, alias="writeInterval")
    surface_integration: bool = Field(
        default=True,
        alias="surfaceIntegration",
        description=(
            "Use n*(n dot Sf) for immersed area vectors, with n the "
            "fluid-outward surface normal, to weight Cartesian projections "
            "without counting the surface area multiple times."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _infer_mode(cls, data: dict[str, object]) -> dict[str, object]:
        coord = data.get("local_coord")
        if isinstance(coord, dict) and "mode" not in coord:
            has_lift, has_pitch = "lift_dir" in coord, "pitch_axis" in coord
            if has_lift == has_pitch:
                raise ValueError(
                    "local_coord needs exactly one of lift_dir / pitch_axis"
                )
            local_coord: dict[str, object] = {}
            for key, value in coord.items():
                if isinstance(key, str):
                    local_coord[key] = value
            local_coord["mode"] = (
                ForceCoordMode.DRAG_LIFT
                if has_lift
                else ForceCoordMode.DRAG_PITCH
            )
            data["local_coord"] = local_coord
        return data


# ---------------------------------------------------------------------------
# ContinuityError configuration
# ---------------------------------------------------------------------------
class ContinuityErrorConfig(OpenFoamModel, frozen=True):
    """How often the local and global continuity errors are written."""

    write_interval: int = Field(default=1, ge=1, alias="writeInterval")


# ---------------------------------------------------------------------------
# SolverInfo configuration
# ---------------------------------------------------------------------------
class SolverInfoConfig(OpenFoamModel, frozen=True):
    """Select solver reports and optional per-region Poisson residuals."""

    fields: list[str] | None = None
    write_interval: int = Field(default=1, ge=1, alias="writeInterval")
    region_residuals: bool = Field(default=False, alias="regionResiduals")


# ---------------------------------------------------------------------------
# PostProcessing configuration
# ---------------------------------------------------------------------------
class PostProcessingConfig(OpenFoamModel, frozen=True):
    """Reports evaluated after completed steps, with independent intervals."""

    force_coeff: ForceCoeffConfig | None = Field(
        default=None, alias="forceCoeff"
    )
    continuity_error: ContinuityErrorConfig | None = Field(
        default=None, alias="continuityError"
    )
    solver_info: SolverInfoConfig | None = Field(
        default=None, alias="solverInfo"
    )
    region_statistics: RegionStatisticsConfig | None = Field(
        default=None, alias="regionStatistics"
    )
