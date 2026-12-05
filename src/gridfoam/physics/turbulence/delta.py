"""LES/DES filter widths."""

from __future__ import annotations

import torch
from jaxtyping import Float
from torch import Tensor


def cube_root_vol_delta(
    volumes: Float[Tensor, " C"], coeff: float = 1.0
) -> Float[Tensor, " C"]:
    """LES/DES filter length from cell volume.

    Returns ``coeff * V^{1/3}`` (OpenFOAM ``cubeRootVol`` delta).

    Parameters
    ----------
    volumes : Tensor
        Cell volumes, one value per cell.
    coeff : float, optional
        Multiplier on each cube root, defaulting to 1.

    Returns
    -------
    Tensor
        One filter length per cell.
    """
    return coeff * torch.pow(volumes, 1.0 / 3.0)
