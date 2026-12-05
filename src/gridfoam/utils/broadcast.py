"""Rank alignment for face and cell tensors."""

from __future__ import annotations

from jaxtyping import Shaped
from torch import Tensor


def broadcast_to(
    tensor: Shaped[Tensor, " N *a"], like: Shaped[Tensor, " M *s"]
) -> Shaped[Tensor, " N ..."]:
    """Align ranks so ``tensor`` broadcasts to ``like``.

    A length-``[N]`` vector gains trailing singletons; same-rank tensors
    pass through. Leading size need not match ``M``.

    Parameters
    ----------
    tensor : Tensor
        Tensor aligned to ``like``, with trailing singletons added
        when only ``tensor`` has rank one.
    like : Tensor
        Tensor whose rank ``tensor`` must match.

    Returns
    -------
    Tensor
        ``tensor`` with rank equal to ``like``.

    Raises
    ------
    ValueError
        ``tensor`` has a rank other than one or ``like``'s rank.
    """
    if tensor.dim() == like.dim():
        return tensor
    if tensor.dim() != 1:
        raise ValueError(
            "cannot broadcast shape "
            + f"{tuple(tensor.shape)} to rank {like.dim()}"
        )
    return tensor.reshape(tensor.shape[0], *([1] * (like.dim() - 1)))
