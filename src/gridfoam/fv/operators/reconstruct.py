"""Reconstruct a cell vector from a face flux, OpenFOAM ``fvc::reconstruct``.

The cell vector is::

    U = inv(Σ n̂⊗Sf) · Σ (n̂ φ)

``n̂`` is the unit face normal.  This is OpenFOAM
``inv(surfaceSum(SfHat Sf)) & surfaceSum(SfHat phi)``.
An internal face adds that contribution to the owner and the neighbour.
A boundary face, including each side of an immersed face, adds the
outward area of that side to the adjacent cell only.  The result has no
boundary values; the caller corrects the field it is written into.
"""

from __future__ import annotations

import torch
from jaxtyping import Float, Int
from torch import Tensor

from gridfoam.core.fields.face import FaceField
from gridfoam.utils.safe import safe_unit_vector


def reconstruct(phi: FaceField) -> Float[Tensor, " C 3"]:
    """Cell vector whose face flux is ``phi``.

    The reconstructed vector is::

        U = inv(Σ n̂⊗Sf) · Σ (n̂ φ)

    ``n̂`` is the unit face normal.

    Parameters
    ----------
    phi : FaceField
        Scalar flux.  Internal values are positive along ``Sf``.
        Boundary values are positive out of the adjacent cell.

    Returns
    -------
    Tensor
        Reconstructed vector, shape ``(num_cells, 3)``.  A cell whose
        area tensor is singular gets the pseudoinverse, which is zero
        when the cell has no faces.
        Physical units are ``[phi] / area``; no metadata is attached.
    """
    if phi.component_shape != ():
        raise ValueError(
            "reconstruct expects a scalar face flux, "
            + f"got component shape {phi.component_shape}"
        )
    grid = phi.grid
    tensor = torch.zeros(
        (grid.num_cells, 3, 3), dtype=phi.single.dtype, device=phi.single.device
    )
    vector = torch.zeros(
        (grid.num_cells, 3), dtype=phi.single.dtype, device=phi.single.device
    )
    internal = grid.internal
    tensor, vector = _accumulate_oriented_face(
        tensor, vector, internal.owner_s, internal.Sf_s, phi.single
    )
    tensor, vector = _accumulate_oriented_face(
        tensor, vector, internal.neighbour_s, internal.Sf_s, phi.single
    )
    for kind, side in grid.boundary_keys:
        tensor, vector = _accumulate_oriented_face(
            tensor,
            vector,
            grid.boundary_cells(kind, side),
            grid.boundary_Sf(kind, side),
            phi.boundary_side(kind, side),
        )
    inverse = torch.linalg.pinv(tensor)
    return torch.einsum("cij,cj->ci", inverse, vector)


def _accumulate_oriented_face(
    tensor: Float[Tensor, " C 3 3"],
    vector: Float[Tensor, " C 3"],
    cells: Int[Tensor, " N"],
    area: Float[Tensor, " N 3"],
    flux: Float[Tensor, " N"],
) -> tuple[Float[Tensor, " C 3 3"], Float[Tensor, " C 3"]]:
    """Add ``n⊗Sf`` and ``n phi`` of these faces onto ``cells``."""
    if cells.numel() == 0:
        return tensor, vector
    hat = safe_unit_vector(area)
    outer = hat[:, :, None] * area[:, None, :]
    tensor = tensor.index_add(0, cells, outer)
    vector = vector.index_add(0, cells, hat * flux[:, None])
    return tensor, vector
