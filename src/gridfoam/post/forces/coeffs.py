"""Dimensionless force and moment coefficients in a local basis."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Float

from gridfoam.post.forces._coord import OrthonormalCoord


@dataclass(frozen=True)
class ForceCoeffs:
    """Dimensionless drag, side, lift and moment coefficients at one time.

    Includes OpenFOAM-style front and rear axle splits such as ``Cd_f`` and
    ``Cd_r``.
    """

    time: float
    Cd: Float[torch.Tensor, ""]
    Cd_f: Float[torch.Tensor, ""]
    Cd_r: Float[torch.Tensor, ""]
    Cl: Float[torch.Tensor, ""]
    Cl_f: Float[torch.Tensor, ""]
    Cl_r: Float[torch.Tensor, ""]
    CmPitch: Float[torch.Tensor, ""]
    CmRoll: Float[torch.Tensor, ""]
    CmYaw: Float[torch.Tensor, ""]
    Cs: Float[torch.Tensor, ""]
    Cs_f: Float[torch.Tensor, ""]
    Cs_r: Float[torch.Tensor, ""]

    @classmethod
    def from_force_moment(
        cls,
        *,
        time: float,
        force: Float[torch.Tensor, " 3"],
        moment: Float[torch.Tensor, " 3"],
        coord: OrthonormalCoord,
        force_scale: float,
        moment_scale: float,
    ) -> ForceCoeffs:
        """Project loads onto ``coord`` and divide by the reference scales.

        Front/rear constituents follow the OpenFOAM axle split. Gradients are
        preserved.

        Parameters
        ----------
        time : float
            Simulation time stored on the coefficients.
        force : torch.Tensor
            Force vector to project.
        moment : torch.Tensor
            Moment vector to project.
        coord : OrthonormalCoord
            Basis used to project the loads.
        force_scale : float
            Divisor for the force coefficients.
        moment_scale : float
            Divisor for the moment coefficients.

        Returns
        -------
        ForceCoeffs
            Projected coefficients, including the axle split.
        """
        Cd = torch.sum(force * coord.e1, dim=0) / force_scale
        Cs = torch.sum(force * coord.e2, dim=0) / force_scale
        Cl = torch.sum(force * coord.e3, dim=0) / force_scale
        CmRoll = torch.sum(moment * coord.e1, dim=0) / moment_scale
        CmPitch = torch.sum(moment * coord.e2, dim=0) / moment_scale
        CmYaw = torch.sum(moment * coord.e3, dim=0) / moment_scale

        return cls(
            time=time,
            Cd=Cd,
            Cd_f=0.5 * Cd + CmRoll,
            Cd_r=0.5 * Cd - CmRoll,
            Cl=Cl,
            Cl_f=0.5 * Cl + CmPitch,
            Cl_r=0.5 * Cl - CmPitch,
            CmPitch=CmPitch,
            CmRoll=CmRoll,
            CmYaw=CmYaw,
            Cs=Cs,
            Cs_f=0.5 * Cs + CmYaw,
            Cs_r=0.5 * Cs - CmYaw,
        )
