"""Kovasznay flow at ``Re = 40`` shared by the Navier-Stokes checks.

The case file is ``verifications/analytical/kovasznay/case.yaml``.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import Tensor
from verifications._common import set_velocity_patches

from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.runner import Simulation

RE = 40.0
LAMBDA = RE / 2.0 - math.sqrt((RE / 2.0) ** 2 + 4.0 * math.pi**2)
CASE = (
    Path(__file__).resolve().parent / "analytical" / "kovasznay" / "case.yaml"
)
MESHES = ((12, 16), (24, 32), (48, 64))
WALLS = (
    DomainBoundaryPatch.X_MINUS,
    DomainBoundaryPatch.X_PLUS,
    DomainBoundaryPatch.Y_MINUS,
    DomainBoundaryPatch.Y_PLUS,
)


def u_exact(x_coord: Tensor, y_coord: Tensor) -> Tensor:
    """Return the streamwise Kovasznay velocity.

    Parameters
    ----------
    x_coord, y_coord : Tensor
        Point coordinates.

    Returns
    -------
    Tensor
        ``u`` at the points.
    """
    wave = torch.exp(LAMBDA * x_coord) * torch.cos(2.0 * math.pi * y_coord)
    return 1.0 - wave


def v_exact(x_coord: Tensor, y_coord: Tensor) -> Tensor:
    """Return the cross-stream Kovasznay velocity.

    Parameters
    ----------
    x_coord, y_coord : Tensor
        Point coordinates.

    Returns
    -------
    Tensor
        ``v`` at the points.
    """
    return (
        LAMBDA
        / (2.0 * math.pi)
        * torch.exp(LAMBDA * x_coord)
        * torch.sin(2.0 * math.pi * y_coord)
    )


def exact_velocity(points: Tensor) -> Tensor:
    """Return the exact Kovasznay velocity at ``points``.

    Parameters
    ----------
    points : Tensor
        Coordinates, ``(n, 3)``.

    Returns
    -------
    Tensor
        Velocity ``(u, v, 0)``, ``(n, 3)``.
    """
    value = torch.zeros(points.shape[0], 3, dtype=points.dtype)
    value[:, 0] = u_exact(points[:, 0], points[:, 1])
    value[:, 1] = v_exact(points[:, 0], points[:, 1])
    return value


def set_exact_walls(case: Simulation, index: int, time: float) -> None:
    """Install the exact velocity on every in-plane wall before step one.

    Parameters
    ----------
    case : Simulation
        Running simulation.
    index : int
        Step about to be solved.
    time : float
        Time of that step (unused).
    """
    if index != 1:
        return
    grid = case.mesh.grid
    set_velocity_patches(
        case,
        {
            patch: exact_velocity(
                grid.patches[patch][0].face_centers(grid.cell_centers)
            )
            for patch in WALLS
        },
    )
