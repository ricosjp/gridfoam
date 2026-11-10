"""``reconstruct`` recovers a cell velocity from its face flux.

Empty spanwise patches drop the corresponding area, so the check uses a
cube with one refined octant and no empty patches. A uniform velocity
and the linear field ``(x, 2y, -3z)`` are recovered at cell centres.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from tests.helpers import refined_3d_grid
from torch import Tensor

from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.interface import IGrid
from gridfoam.fv import reconstruct
from gridfoam.utils.dimensions import dimVolumetricFlux


def _flux_from_velocity(
    grid: IGrid, at_point: Callable[[Tensor], Tensor]
) -> FaceField:
    """Integrate ``U(x_f) · Sf`` on internal faces and boundary sides.

    Parameters
    ----------
    grid : IGrid
        Grid that owns the faces.
    at_point : callable
        Maps face centres ``[N, 3]`` to a velocity ``[N, 3]``.

    Returns
    -------
    FaceField
        Scalar flux. Internal values follow ``Sf``; boundary values are
        outward.
    """
    internal = grid.internal
    centres = grid.face_centers[internal.single_idx]
    single = torch.sum(at_point(centres) * internal.Sf_s, dim=1)
    phi = FaceField.zeros(grid, dimVolumetricFlux).with_single(single)
    for kind, side in grid.boundary_keys:
        face_centres = grid.boundary_centers(kind, side)
        area = grid.boundary_Sf(kind, side)
        phi = phi.with_boundary_side(
            kind, side, torch.sum(at_point(face_centres) * area, dim=1)
        )
    return phi


def test_reconstruct_recovers_a_uniform_velocity() -> None:
    """A constant velocity is recovered in every cell of a refined cube."""
    grid = refined_3d_grid()
    velocity = torch.tensor(
        [1.0, 0.5, -0.25], dtype=grid.dtype, device=grid.device
    )
    phi = _flux_from_velocity(
        grid, lambda centres: velocity.expand(centres.shape[0], 3)
    )

    reconstructed = reconstruct(phi)

    torch.testing.assert_close(
        reconstructed, velocity.expand_as(reconstructed), atol=1e-12, rtol=1e-12
    )


def test_reconstruct_recovers_a_linear_velocity() -> None:
    """``U = (x, 2y, -3z)`` is recovered at cell centres."""
    grid = refined_3d_grid()
    scale = torch.tensor([1.0, 2.0, -3.0], dtype=grid.dtype, device=grid.device)

    def at_point(centres: torch.Tensor) -> torch.Tensor:
        return centres * scale

    reconstructed = reconstruct(_flux_from_velocity(grid, at_point))
    expected = grid.cell_centers * scale
    torch.testing.assert_close(reconstructed, expected, atol=1e-12, rtol=1e-12)
