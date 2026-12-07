"""Helpers shared by several ``validations`` scripts."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor

from gridfoam.core.grid.interfaces import IGrid
from gridfoam.core.grid.patch_faces import PatchFaces


def floor_profile(
    grid: IGrid, velocity: Tensor, *, step: float, height: float, row: float
) -> tuple[Tensor, Tensor]:
    """Return the lowest cell row behind a backward-facing step.

    Parameters
    ----------
    grid : IGrid
        Step grid with the floor at ``y = 0``.
    velocity : Tensor
        Cell velocity, ``(num_cells, 3)``.
    step : float
        ``x`` of the step edge.
    height : float
        Step height used to scale the distance.
    row : float
        Height of the first cell row; cells below it are on the floor.

    Returns
    -------
    tuple of Tensor
        Distance behind the step over ``height`` and ``u``, ordered by
        ``x``, on the CPU.
    """
    centers = grid.cell_centers
    floor = (centers[:, 1] < row) & (centers[:, 0] > step)
    order = torch.argsort(centers[floor, 0])
    x_coord = (centers[floor, 0][order] - step) / height
    return x_coord.cpu(), velocity[floor, 0][order].cpu()


def reattachment(x_coord: Tensor, speed: Tensor) -> float | None:
    """Return the last negative-to-positive crossing of ``speed``.

    The crossing is interpolated linearly between the two floor cells.

    Parameters
    ----------
    x_coord : Tensor
        Increasing floor positions.
    speed : Tensor
        Streamwise velocity at those positions.

    Returns
    -------
    float or None
        Crossing position, or ``None`` when the flow never reverses.
    """
    found = None
    for index in range(1, x_coord.numel()):
        before, after = float(speed[index - 1]), float(speed[index])
        if before < 0.0 <= after:
            x0, x1 = float(x_coord[index - 1]), float(x_coord[index])
            found = x0 + (x1 - x0) * (-before) / (after - before)
    return found


def subset_faces(side: PatchFaces, keep: Tensor) -> PatchFaces:
    """Return the faces of ``side`` selected by ``keep``.

    Parameters
    ----------
    side : PatchFaces
        Patch block to restrict.
    keep : Tensor
        Boolean mask over the faces of ``side``.

    Returns
    -------
    PatchFaces
        The kept faces with every per-face array restricted alike.
    """
    idx = side.idx[keep]
    mask = torch.zeros_like(side.mask)
    mask[idx] = True
    return replace(
        side,
        mask=mask,
        idx=idx,
        adj_cells=side.adj_cells[keep],
        d_vec=side.d_vec[keep],
        mag_d=side.mag_d[keep],
        Sf=side.Sf[keep],
        mag_Sf=side.mag_Sf[keep],
        near_boundary=side.near_boundary[keep],
        anchor_id=side.anchor_id[keep],
        wall_normal=side.wall_normal[keep],
        half_width=side.half_width[keep],
    )
