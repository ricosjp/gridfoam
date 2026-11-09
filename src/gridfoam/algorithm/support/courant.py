"""Courant number and ``setDeltaT``.

``courant_number`` is the incompressible ``CourantNo`` header:
``0.5 * surfaceSum(|phi|) / V * deltaT``.  An immersed face contributes
``|phi|`` once to each of its two cells.  ``next_delta_t`` is
``setDeltaT``: the step may shrink at once, and growth is limited to a
factor of 1.2.  ``maxDeltaT`` is optional because ``controlDict`` here
does not store it; OpenFOAM's default is large enough to leave the step
unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields import FaceField


@dataclass(frozen=True)
class CourantNumber:
    """Mean and maximum Courant number.

    Attributes
    ----------
    maximum : float
        OpenFOAM ``CoNum``.
    mean : float
        OpenFOAM ``meanCoNum``.
    """

    maximum: float
    mean: float


def courant_number(phi: FaceField, dt: float) -> CourantNumber:
    """Volume-weighted Courant number of a flux.

    Parameters
    ----------
    phi : FaceField
        Volumetric flux.  Boundary blocks are positive out of the cell.
    dt : float
        Time step the number is reported for.
    """
    if phi.component_shape != ():
        raise ValueError(
            "Courant number expects a scalar flux, "
            + f"got component shape {phi.component_shape}"
        )
    if not torch.isfinite(torch.tensor(dt)) or dt <= 0:
        raise ValueError("Courant number needs a finite positive time step")
    grid = phi.grid
    # 0.5 * surfaceSum(|phi|) / V * dt, as a maximum and a volume mean.
    summed = _surface_sum_mag(phi)
    per_volume = summed / grid.cell_volumes
    total_volume = grid.cell_volumes.sum()
    half_dt = 0.5 * dt
    return CourantNumber(
        maximum=float((half_dt * per_volume.max()).item()),
        mean=float((half_dt * summed.sum() / total_volume).item()),
    )


def next_delta_t(
    dt: float,
    courant_max: float,
    max_co: float,
    *,
    max_delta_t: float | None = None,
) -> float:
    """Next step that tracks ``maxCo``.

    Parameters
    ----------
    dt : float
        Current time step.
    courant_max : float
        Maximum Courant number of that step.
    max_co : float
        Target maximum, OpenFOAM ``maxCo``.
    max_delta_t : float, optional
        Upper bound, OpenFOAM ``maxDeltaT``.
    """
    # Shrink at once. Growth is capped at 1.2 and damped by 0.1*factor.
    factor = max_co / (courant_max + 1e-15)
    factor = min(factor, 1.0 + 0.1 * factor, 1.2)
    step = factor * dt
    if max_delta_t is not None:
        step = min(step, max_delta_t)
    return step


def _surface_sum_mag(phi: FaceField) -> Float[Tensor, " C"]:
    """``surfaceSum(mag(phi))`` without dividing by the cell volume."""
    grid = phi.grid
    acc = torch.zeros(
        grid.num_cells, dtype=phi.single.dtype, device=phi.single.device
    )
    acc = acc.index_add(0, grid.internal.owner_s, phi.single.abs())
    acc = acc.index_add(0, grid.internal.neighbour_s, phi.single.abs())
    for kind, side in grid.boundary_keys:
        acc = acc.index_add(
            0,
            grid.boundary_cells(kind, side),
            phi.boundary_side(kind, side).abs(),
        )
    return acc
