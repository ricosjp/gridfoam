"""Predicted velocity of the pressure equation, OpenFOAM ``constrainHbyA``.

SIMPLE, PISO and PIMPLE all form ``HbyA = rAU * H(U)`` and then copy the
velocity boundary onto patches that are not assignable.  A pressure
patch of type ``fixedFluxExtrapolatedPressure`` is the OpenFOAM exception;
that condition is not implemented, so every non-assignable velocity patch
is constrained.
"""

from __future__ import annotations

from dataclasses import replace

from jaxtyping import Float
from torch import Tensor

from gridfoam.boundary.conditions.basic import ZeroGradientBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField, require_boundary
from gridfoam.meta.field_names import HBY_A, VELOCITY
from gridfoam.utils.dimensions import dimVelocity


def constrain_hby_a(
    hby_a: Float[Tensor, "C 3"], velocity: CellField
) -> CellField:
    """Cell values ``rAU H(U)`` with the velocity boundary where required.

    Parameters
    ----------
    hby_a : torch.Tensor
        Predicted cell velocity, shape ``(n_cells, 3)``.
    velocity : CellField
        Momentum unknown.  Its evaluated boundary is copied onto every
        patch whose condition is not ``assignable``.

    Returns
    -------
    CellField
        Field named ``HbyA``.  The stored boundary is what ``fvc::flux``
        reads.  Re-evaluating the zero-gradient conditions would drop the
        constrained patches.
    """
    if hby_a.shape != velocity.data.shape:
        raise ValueError(
            "HbyA shape "
            + f"{tuple(hby_a.shape)} does not match {velocity.name or VELOCITY}"
        )
    velocity_boundary = require_boundary(velocity)
    grid = velocity.grid
    patches = {name: ZeroGradientBC() for name in grid.patches}
    field = CellField.zeros(
        grid, dimVelocity, (3,), boundary_conditions=patches, name=HBY_A
    )
    field = correct_boundary(field.with_data(hby_a))
    boundary = require_boundary(field)
    psi = boundary.psi
    velocity_psi = velocity_boundary.psi
    assert velocity.boundary is not None
    # noSlip and fixedValue take U's boundary. Assignable patches
    # (inletOutlet) keep the zero-gradient extrapolation of HbyA.
    for name, blocks in grid.patches.items():
        if velocity.boundary.patches[name].assignable:
            continue
        for patch in blocks:
            if patch.num_faces == 0:
                continue
            copied = velocity_psi.boundary_side(patch.kind, patch.side)[
                patch.idx
            ]
            psi = psi.scatter_boundary_side(
                patch.kind, patch.side, patch.idx, copied
            )
    values = replace(boundary, psi=psi)
    assert field.boundary is not None
    return replace(field, boundary=replace(field.boundary, values=values))
