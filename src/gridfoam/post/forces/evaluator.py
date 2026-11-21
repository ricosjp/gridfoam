"""Evaluate forces and moments using explicit fields from the current step."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from gridfoam.core.fields import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.meta.config.patch_name import expand_patch_names
from gridfoam.meta.config.post_process import ForceCoeffConfig
from gridfoam.post.forces._coord import OrthonormalCoord
from gridfoam.post.forces.coeffs import ForceCoeffs
from gridfoam.post.forces.integration import SurfaceForces, integrate_forces
from gridfoam.utils.dimensions import (
    assert_compatible,
    dimKinematicPressure,
    dimVelocity,
    dimViscosity,
)

COEFFICIENT_COLUMNS = (
    "Cd",
    "Cd_f",
    "Cd_r",
    "Cl",
    "Cl_f",
    "Cl_r",
    "CmPitch",
    "CmRoll",
    "CmYaw",
    "Cs",
    "Cs_f",
    "Cs_r",
)


@dataclass(frozen=True)
class ForceResult:
    """Dimensional pressure/viscous loads and nondimensional coefficients."""

    loads: SurfaceForces
    coefficients: ForceCoeffs

    def csv_row(self) -> list[float]:
        """Return time and scalar coefficients in CSV column order."""
        coefficients = self.coefficients
        return [
            coefficients.time,
            *(
                float(getattr(coefficients, name).item())
                for name in COEFFICIENT_COLUMNS
            ),
        ]


class ForceEvaluator:
    """Fixed patch/coordinate selection; fields are supplied on every call.

    Positive force acts on the body or domain boundary. ``rho`` converts
    kinematic pressure and viscosity to physical forces. Pass absolute
    kinematic pressure for buoyant cases, after reconstructing p from p_rgh.
    The returned tensors retain autograd history; CSV conversion detaches
    only the scalar values being written.
    """

    def __init__(
        self, grid: IGrid, config: ForceCoeffConfig, scheme: IDiscretization
    ) -> None:
        self.grid, self.config, self.scheme = grid, config, scheme
        self.patches = expand_patch_names(config.patches, grid.patches)
        if not self.patches:
            raise ValueError("forceCoeff requires at least one patch")
        missing = set(self.patches) - grid.patches.keys()
        if missing:
            raise ValueError(
                f"forceCoeff: patches are not on the grid: {missing}"
            )
        self.coordinate = OrthonormalCoord.from_local_coord(
            config.local_coord
        ).on_device(dtype=grid.dtype, device=grid.device)
        self.center = torch.tensor(
            config.local_coord.center_of_rotation,
            dtype=grid.dtype,
            device=grid.device,
        )
        if not torch.isfinite(self.center).all():
            raise ValueError("center_of_rotation must be finite")
        self.force_scale = 0.5 * config.rho * config.mag_u_ref**2 * config.a_ref
        self.moment_scale = self.force_scale * config.l_ref
        if not all(
            math.isfinite(scale) and scale > 0
            for scale in (self.force_scale, self.moment_scale)
        ):
            raise ValueError(
                "force coefficient reference scales must be finite and positive"
            )

    def evaluate(
        self,
        pressure: CellField,
        velocity: CellField,
        nu_eff: CellField,
        *,
        time: float,
    ) -> ForceResult:
        """Integrate corrected boundaries at the supplied simulation time.

        Parameters
        ----------
        pressure : CellField
            Kinematic pressure on this evaluator's grid.
        velocity : CellField
            Velocity on this evaluator's grid.
        nu_eff : CellField
            Effective kinematic viscosity on this evaluator's grid.
        time : float
            Finite simulation time.

        Returns
        -------
        ForceResult
            Integrated loads and coefficients.

        Raises
        ------
        ValueError
            ``time`` is not finite, or a field has the wrong grid, shape
            or dimensions.
        """
        if not math.isfinite(time):
            raise ValueError("force evaluation time must be finite")
        for value, shape, dimension in (
            (pressure, (), dimKinematicPressure),
            (velocity, (3,), dimVelocity),
            (nu_eff, (), dimViscosity),
        ):
            if value.grid is not self.grid or value.component_shape != shape:
                raise ValueError(
                    f"{value.name}: force field has the wrong grid or shape"
                )
            assert_compatible(value.dimension, dimension, value.name)
        loads = integrate_forces(
            (side for name in self.patches for side in self.grid.patches[name]),
            pressure,
            velocity,
            nu_eff,
            self.scheme.fvc.grad(velocity),
            rho=self.config.rho,
            center=self.center,
            surface_integration=self.config.surface_integration,
        )
        coefficients = ForceCoeffs.from_force_moment(
            time=time,
            force=loads.force,
            moment=loads.moment,
            coord=self.coordinate,
            force_scale=self.force_scale,
            moment_scale=self.moment_scale,
        )
        return ForceResult(loads, coefficients)
