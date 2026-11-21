"""Velocity kinematics the turbulence closures read."""

from __future__ import annotations

from jaxtyping import Float
from torch import Tensor

from gridfoam.boundary.correct import (
    correct_inlet_outlet,
)
from gridfoam.core.fields import CellField, FaceField
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.div import gauss_div
from gridfoam.physics.turbulence._tensor import dev_two_symm, double_dot


def strain_production(
    gradient: Float[Tensor, " C 3 3"],
) -> Float[Tensor, " C"]:
    """Turbulent kinetic-energy production factor ``G / nu``.

    Contracts the velocity gradient with its traceless twice-symmetric
    part so that ``nut * result`` is the Boussinesq production ``G``.
    Matches OpenFOAM ``grad(U) && devTwoSymm(grad(U))``.

    Parameters
    ----------
    gradient : Tensor
        Velocity gradient, shape ``(cells, 3, 3)``.

    Returns
    -------
    Tensor
        One production-over-viscosity value per cell.
    """
    return double_dot(gradient, dev_two_symm(gradient))


def velocity_gradient(
    velocity: CellField, phi: FaceField, scheme: IDiscretization
) -> Float[Tensor, " C 3 3"]:
    """Cell gradient of the boundary-corrected velocity.

    Parameters
    ----------
    velocity : CellField
        Momentum unknown. Corrected with ``phi`` before the gradient.
    phi : FaceField
        Face flux used by inlet/outlet boundary conditions.
    scheme : IDiscretization
        ``grad(U)`` scheme.

    Returns
    -------
    Tensor
        ``grad(U)``, shape ``(n_cells, 3, 3)``.
    """
    corrected = correct_inlet_outlet(velocity, phi)
    return scheme.fvc.grad(corrected)


def velocity_divergence(phi: FaceField) -> Float[Tensor, " C"]:
    """Cell divergence of the face flux.

    Parameters
    ----------
    phi : FaceField
        Scalar volumetric flux.

    Returns
    -------
    Tensor
        ``div(phi)``, one value per cell.

    Raises
    ------
    ValueError
        ``div(phi)`` is not one value per cell.
    """
    divergence = gauss_div(phi.grid, phi)
    if divergence.shape != (phi.grid.num_cells,):
        raise ValueError("div(phi) must be one value per cell")
    return divergence
