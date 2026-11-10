"""Cell divergence of a prescribed face flux, divided by cell volume.

``gauss_div`` returns ``sum_f flux / V``. The flux of ``U = (x, 0, 0)``
therefore has cell divergence 1, including on one level of octree
refinement. A uniform velocity has zero divergence.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from tests.helpers import make_grid, refined_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.interface import IGrid
from gridfoam.fv import div, gauss_div
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless, dimVolumetricFlux


def _velocity_flux(
    grid: IGrid, velocity_x: Callable[[Tensor], Tensor]
) -> FaceField:
    """Face flux ``U · Sf`` with ``U = (velocity_x, 0, 0)``.

    Parameters
    ----------
    grid : IGrid
        Grid that owns the faces.
    velocity_x : callable
        Maps face-centre coordinates ``[N, 3]`` to the x velocity ``[N]``.

    Returns
    -------
    FaceField
        Scalar flux, positive along internal ``Sf`` and outward on
        boundary sides.
    """
    internal = grid.internal
    single = velocity_x(grid.face_centers[internal.single_idx])
    phi = FaceField.zeros(grid, dimVolumetricFlux).with_single(
        single * internal.Sf_s[:, 0]
    )
    for kind, side in grid.boundary_keys:
        centres = grid.boundary_centers(kind, side)
        area = grid.boundary_Sf(kind, side)
        phi = phi.with_boundary_side(
            kind, side, velocity_x(centres) * area[:, 0]
        )
    return phi


def _linear_velocity(grid: IGrid) -> CellField:
    """Cell velocity ``(x, 0, 0)`` with the same value on boundary faces.

    Parameters
    ----------
    grid : IGrid
        Cartesian grid. Empty patches keep ``EmptyBC``.

    Returns
    -------
    CellField
        Corrected vector field, component shape ``(3,)``.
    """
    data = torch.zeros(
        (grid.num_cells, 3), dtype=grid.dtype, device=grid.device
    )
    data[:, 0] = grid.cell_centers[:, 0]
    patches: dict = {}
    for name, blocks in grid.patches.items():
        if blocks and all(block.Sf.abs().sum() == 0 for block in blocks):
            patches[name] = EmptyBC()
            continue
        block = blocks[0]
        centres = grid.boundary_centers(block.kind, block.side)[block.idx]
        value = torch.zeros(
            (block.num_faces, 3), dtype=grid.dtype, device=grid.device
        )
        value[:, 0] = centres[:, 0]
        patches[name] = DirichletBC(value)
    return correct_boundary(
        CellField(
            grid, data, dimless, name=field_name("U")
        ).with_boundary_conditions(patches)
    )


def test_div_of_linear_flux_is_one_per_volume() -> None:
    """``U = (x, 0, 0)`` has divergence 1 after dividing by cell volume."""
    grid = refined_grid()
    phi = _velocity_flux(grid, lambda centres: centres[:, 0])

    divergence = gauss_div(grid, phi)

    torch.testing.assert_close(
        divergence, torch.ones_like(divergence), atol=1e-12, rtol=1e-12
    )
    assert grid.cell_volumes.max() > 2.0 * grid.cell_volumes.min()


def test_div_of_uniform_flux_vanishes() -> None:
    """``U = (1, 0, 0)`` is divergence-free on a refined Cartesian mesh."""
    grid = refined_grid()
    phi = _velocity_flux(
        grid, lambda centres: torch.ones(centres.shape[0], dtype=centres.dtype)
    )

    divergence = gauss_div(grid, phi)

    torch.testing.assert_close(
        divergence, torch.zeros_like(divergence), atol=1e-12, rtol=1e-12
    )


def test_div_of_cell_velocity_matches_gauss_div() -> None:
    """``div`` of the cell velocity ``(x, 0, 0)`` is 1 on a Cartesian mesh.

    The last axis is contracted with ``Sf``. Boundary values are the
    face-centre velocity, so every cell, not only the interior, is exact.
    """
    grid = make_grid((4, 4, 1))
    velocity = _linear_velocity(grid)
    assert velocity.component_shape == (3,)

    divergence = div(velocity)

    torch.testing.assert_close(
        divergence,
        torch.ones(grid.num_cells, dtype=grid.dtype),
        atol=1e-12,
        rtol=1e-12,
    )
    assert divergence.shape == (grid.num_cells,)
