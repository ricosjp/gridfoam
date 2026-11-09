"""Batched 3 by 3 tensor algebra used by the turbulence closures."""

from __future__ import annotations

import torch
from jaxtyping import Float
from torch import Tensor


def symm(grad: Float[Tensor, " *b 3 3"]) -> Float[Tensor, " *b 3 3"]:
    """Symmetric part of a batch of matrices.

    Parameters
    ----------
    grad : Tensor
        Batch of 3 by 3 matrices.

    Returns
    -------
    Tensor
        Half the sum of each matrix and its transpose.
    """
    return 0.5 * (grad + grad.transpose(-1, -2))


def skew(grad: Float[Tensor, " *b 3 3"]) -> Float[Tensor, " *b 3 3"]:
    """Skew-symmetric part of a batch of matrices.

    Parameters
    ----------
    grad : Tensor
        Batch of 3 by 3 matrices.

    Returns
    -------
    Tensor
        Half the difference of each matrix and its transpose.
    """
    return 0.5 * (grad - grad.transpose(-1, -2))


def dev_symm(grad: Float[Tensor, " C 3 3"]) -> Float[Tensor, " C 3 3"]:
    """Deviatoric (traceless) strain-rate tensor.

    Symmetric part of ``grad`` with the isotropic trace removed.

    Parameters
    ----------
    grad : Tensor
        Velocity gradient of shape ``(cells, 3, 3)``.

    Returns
    -------
    Tensor
        Traceless symmetric part of ``grad``.
    """
    symmetric = symm(grad)
    trace = torch.diagonal(symmetric, dim1=-2, dim2=-1).sum(dim=-1)
    eye = torch.eye(3, dtype=grad.dtype, device=grad.device)
    return symmetric - trace[:, None, None] * eye / 3.0


def dev_two_symm(grad: Float[Tensor, " *b 3 3"]) -> Float[Tensor, " *b 3 3"]:
    """Traceless twice-symmetric gradient for stress and production.

    Off-diagonals hold ``grad_ij + grad_ji`` so contractions match OpenFOAM
    ``operator&&`` (``devTwoSymm`` stores one copy per pair).

    Parameters
    ----------
    grad : Tensor
        Batch of 3 by 3 velocity gradients.

    Returns
    -------
    Tensor
        Sum of ``grad`` and its transpose, minus ``(2/3) tr(grad) I``.
    """
    trace = torch.diagonal(grad, dim1=-2, dim2=-1).sum(dim=-1)
    spherical = (2.0 / 3.0) * trace
    eye = torch.eye(3, dtype=grad.dtype, device=grad.device)
    doubled = grad + grad.transpose(-1, -2)
    return doubled - spherical[..., None, None] * eye


def mag_sqr(tensor: Float[Tensor, " *b 3 3"]) -> Float[Tensor, " *b"]:
    """Squared Frobenius norm of each matrix.

    Parameters
    ----------
    tensor : Tensor
        Batch of 3 by 3 matrices.

    Returns
    -------
    Tensor
        Sum of the squared entries of each matrix.
    """
    return double_dot(tensor, tensor)


def double_dot(
    left: Float[Tensor, " *b 3 3"], right: Float[Tensor, " *b 3 3"]
) -> Float[Tensor, " *b"]:
    """Frobenius inner product ``sum_ij left_ij right_ij`` per batch.

    Parameters
    ----------
    left : Tensor
        Left-hand batch of 3 by 3 matrices.
    right : Tensor
        Right-hand batch of 3 by 3 matrices.

    Returns
    -------
    Tensor
        Product of each pair, summed over both matrix axes.
    """
    return torch.sum(left * right, dim=(-2, -1))
