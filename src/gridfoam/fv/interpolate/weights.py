"""Two-point face weights and the hanging-node corrections.

These helpers do not build a gradient, so ``operators.grad`` can call
them without importing the rest of ``gridfoam.fv.interpolate``.
"""

from __future__ import annotations

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.core.grid.interfaces import IGrid
from gridfoam.utils.broadcast import broadcast_to


def linear_face_values(
    grid: IGrid, psi: Float[Tensor, " C *s"]
) -> Float[Tensor, " Fs *s"]:
    """Uncorrected two-point linear values on single-sided faces.

    Parameters
    ----------
    grid : IGrid
        Grid supplying the owners, neighbours and face weights.
    psi : Tensor
        Cell values, shape ``(C, *s)``.

    Returns
    -------
    Tensor
        Linear values on single-sided faces, shape ``(Fs, *s)``.
    """
    internal = grid.internal
    psi_o, psi_n = psi[internal.owner_s], psi[internal.neighbour_s]
    w = broadcast_to(internal.w_s, psi_o)
    return w * psi_o + (1.0 - w) * psi_n


def correct_hanging_values(
    grid: IGrid, base: Float[Tensor, " Fs *s"], grad: Float[Tensor, " C *s 3"]
) -> Float[Tensor, " Fs *s"]:
    """Add ``grad_f . (C_f - C_w)`` on hanging faces to ``base``.

    ``grad`` needs to be valid only on cells adjacent to hanging faces.

    Parameters
    ----------
    grid : IGrid
        Grid locating the hanging faces and their offsets.
    base : Tensor
        Face values on single-sided faces, shape ``(Fs, *s)``.
    grad : Tensor
        Cell gradient of shape ``(C, *s, 3)``, used on cells next to
        hanging faces.

    Returns
    -------
    Tensor
        Single-sided values with ``grad_f . (C_f - C_w)`` added on
        hanging faces.
    """
    internal = grid.internal
    if internal.num_hanging_faces == 0:
        return base
    hang = internal.hang_idx
    g_o, g_n = grad[internal.owner_s[hang]], grad[internal.neighbour_s[hang]]
    w = broadcast_to(internal.w_s[hang], g_o)
    g_f = w * g_o + (1.0 - w) * g_n
    corr = torch.einsum("n...j,nj->n...", g_f, internal.hang_offset)
    return base.index_add(0, hang, corr)


def sn_grad_hanging_correction(
    grid: IGrid, grad: Float[Tensor, " C *s 3"]
) -> Float[Tensor, " Fh *s"]:
    """Non-orthogonal part of the normal gradient on hanging faces.

    OpenFOAM ``corrected`` snGrad adds
    ``(n - delta deltaCoeffs) · grad_f``.  ``grad_f`` is the linear
    interpolate of the cell gradient.  The normal part cancels, leaving
    ``grad_f · (t_N - t_O) / |d · n|``.

    Parameters
    ----------
    grid : IGrid
        Grid with the hanging-face geometry.
    grad : Tensor
        Cell gradient, shape ``(C, *s, 3)``.

    Returns
    -------
    Tensor
        Non-orthogonal correction on hanging faces, shape ``(Fh, *s)``.
    """
    internal = grid.internal
    hang = internal.hang_idx
    g_o, g_n = grad[internal.owner_s[hang]], grad[internal.neighbour_s[hang]]
    weight = broadcast_to(internal.w_s[hang], g_o)
    grad_f = weight * g_o + (1.0 - weight) * g_n
    tangential = internal.hang_move_N - internal.hang_move_O
    corr = torch.einsum("n...j,nj->n...", grad_f, tangential)
    return broadcast_to(internal.delta_coeffs_s[hang], corr) * corr
