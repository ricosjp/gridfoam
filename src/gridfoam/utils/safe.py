"""Division and normalization that stay finite at zero."""

from __future__ import annotations

from math import sqrt

import torch
from jaxtyping import Bool, Float, Shaped
from torch import Tensor

from gridfoam.utils.constants import (
    FLOAT32_BIG,
    FLOAT32_VSMALL,
    FLOAT64_BIG,
    FLOAT64_VSMALL,
)


def safe_unit_vector(
    values: Float[Tensor, "*shape 3"],
) -> Float[Tensor, "*shape 3"]:
    """``v / |v|``; a zero vector stays zero, not ``nan``.

    Parameters
    ----------
    values : Tensor
        Vectors whose last axis has length 3.

    Returns
    -------
    Tensor
        Unit vectors, with a zero vector left at zero.
    """
    magnitude = torch.linalg.vector_norm(values, dim=-1, keepdim=True)
    safe = torch.where(magnitude > 0, magnitude, torch.ones_like(magnitude))
    hat = values / safe
    return torch.where(magnitude > 0, hat, torch.zeros_like(hat))


def safe_positive_reciprocal(
    values: Float[Tensor, "*shape"],
) -> Float[Tensor, "*shape"]:
    """``1 / values`` where ``values > 0``; otherwise zero.

    Parameters
    ----------
    values : Tensor
        Values inverted where they are positive.

    Returns
    -------
    Tensor
        Reciprocal of positive entries, otherwise zero.
    """
    return _masked_reciprocal(values, values > 0)


def safe_reciprocal(values: Float[Tensor, "*shape"]) -> Float[Tensor, "*shape"]:
    """``1 / values``; zero entries stay zero, not ``inf``.

    Parameters
    ----------
    values : Tensor
        Values to invert.

    Returns
    -------
    Tensor
        Reciprocal, with zero entries left at zero.
    """
    return _masked_reciprocal(values, values != 0)


def _masked_reciprocal(
    values: Float[Tensor, "*shape"], active: Bool[Tensor, "*shape"]
) -> Float[Tensor, "*shape"]:
    """Mask before division so gradients stay finite at excluded zeros."""
    safe = torch.where(active, values, torch.ones_like(values))
    return torch.where(active, 1.0 / safe, torch.zeros_like(values))


def small_like(values: Shaped[Tensor, "*"]) -> Shaped[Tensor, ""]:
    """OpenFOAM ``SMALL``: ``finfo`` epsilon, on ``values`` dtype/device.

    Parameters
    ----------
    values : Tensor
        Tensor whose dtype and device the result follows.

    Returns
    -------
    Tensor
        Scalar ``finfo`` epsilon on that dtype and device.
    """
    floor = float(torch.finfo(values.dtype).eps)
    return values.new_tensor(floor)


def rootvsmall_like(values: Shaped[Tensor, "*"]) -> Shaped[Tensor, ""]:
    """OpenFOAM ``ROOTVSMALL`` on ``values`` dtype/device.

    Parameters
    ----------
    values : Tensor
        Tensor whose dtype and device the result follows.

    Returns
    -------
    Tensor
        Scalar ``ROOTVSMALL`` on that dtype and device.
    """
    if values.dtype == torch.float64:
        floor = sqrt(FLOAT64_VSMALL)
    else:
        floor = sqrt(FLOAT32_VSMALL)
    return values.new_tensor(floor)


def great_like(values: Shaped[Tensor, "*"]) -> Shaped[Tensor, ""]:
    """OpenFOAM ``GREAT`` on ``values`` dtype/device.

    Parameters
    ----------
    values : Tensor
        Tensor whose dtype and device the result follows.

    Returns
    -------
    Tensor
        Scalar ``GREAT`` on that dtype and device.
    """
    if values.dtype == torch.float64:
        ceiling = FLOAT64_BIG
    else:
        ceiling = FLOAT32_BIG
    return values.new_tensor(ceiling)


def vsmall_like(values: Shaped[Tensor, "*"]) -> Shaped[Tensor, ""]:
    """OpenFOAM ``VSMALL`` scalar on ``values`` dtype/device.

    Float64 uses ``FLOAT64_VSMALL``; else ``FLOAT32_VSMALL``.

    Parameters
    ----------
    values : Tensor
        Tensor whose dtype and device the result follows.

    Returns
    -------
    Tensor
        Scalar ``VSMALL`` on that dtype and device.
    """
    if values.dtype == torch.float64:
        floor = FLOAT64_VSMALL
    else:
        floor = FLOAT32_VSMALL
    return values.new_tensor(floor)
