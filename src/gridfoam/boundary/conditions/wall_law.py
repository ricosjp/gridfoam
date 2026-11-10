"""Near-wall layer integrals and the OpenFOAM viscous-sublayer edge.

Every quantity is evaluated on one cut face from its adjacent cell, the
axial distance to the wall hit and the triangle normal. No neighbouring
cells are read, so thin bodies and narrow gaps need no special handling.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def y_plus_lam(*, kappa: float, E: float) -> float:
    """OpenFOAM ``nutWallFunction::yPlusLam``.

    Iterates ``y = ln(E y) / kappa`` from 12. When that exceeds 12, the
    iteration restarts from 13 so the threshold sits above the intersection
    of ``u+ = y+`` and the log law, and the log-law ``nut`` stays positive.

    Parameters
    ----------
    kappa : float
        The von Karman constant.
    E : float
        Log-law roughness constant.

    Returns
    -------
    float
        Dimensionless sublayer edge. About 11.53 for ``kappa = 0.41`` and
        ``E = 9.8``.
    """
    value = 12.0
    for _ in range(10):
        value = math.log(max(E * value, 1.0)) / kappa
    if value > 12.0:
        value += 1.0
        for _ in range(10):
            value = math.log(max(E * value, 1.0)) / kappa
    return value


def y_plus_laminar(*, kappa: float, E: float, like: Tensor) -> Tensor:
    """Intersection of ``u+ = y+`` and the log law ``u+ = ln(E y+)/kappa``.

    Parameters
    ----------
    kappa : float
        The von Karman constant.
    E : float
        Log-law roughness constant.
    like : Tensor
        Tensor whose dtype and device the result follows.

    Returns
    -------
    Tensor
        Scalar ``y+_lam``, about 11.53 for the default constants.
    """
    value = like.new_full((), 11.0)
    for _ in range(10):
        value = torch.log(torch.clamp(E * value, min=1.0)) / kappa
    return value


def sublayer_thickness(
    nu: Tensor, u_k: Tensor, *, kappa: float, E: float
) -> Tensor:
    """Viscous sublayer thickness ``y_v = nu y+_lam / u_k``.

    Parameters
    ----------
    nu : Tensor
        Molecular kinematic viscosity at each face.
    u_k : Tensor
        Velocity scale ``Cmu^(1/4) sqrt(k)`` at each face.
    kappa : float
        The von Karman constant.
    E : float
        Log-law roughness constant.

    Returns
    -------
    Tensor
        ``y_v``. It is ``inf`` where ``u_k`` is zero, so the whole cell
        lies in the sublayer.
    """
    y_lam = y_plus_laminar(kappa=kappa, E=E, like=nu)
    active = u_k > 0
    safe = torch.where(active, u_k, torch.ones_like(u_k))
    return torch.where(
        active, nu * y_lam / safe, torch.full_like(u_k, float("inf"))
    )


def layer_integrals(
    y1: Tensor, y2: Tensor, y_v: Tensor
) -> tuple[Tensor, Tensor]:
    """Log-layer weight and sublayer length of ``[y1, y2]``.

    Parameters
    ----------
    y1 : Tensor
        Near end of the wall-normal interval.
    y2 : Tensor
        Far end of the wall-normal interval, with ``y1 <= y2``.
    y_v : Tensor
        Viscous sublayer thickness.

    Returns
    -------
    log_weight : Tensor
        ``max(0, ln(y2 / max(y1, y_v)))``, the integral of ``1/y`` over
        the part of the interval above the sublayer.
    sublayer : Tensor
        ``max(0, min(y2, y_v) - y1)``, the length inside the sublayer.
    """
    lower = torch.maximum(y1, y_v)
    active = y2 > lower
    safe_lower = torch.where(active, lower, torch.ones_like(lower))
    gap = torch.where(active, y2 - lower, torch.zeros_like(lower))
    log_weight = torch.where(
        active, torch.log1p(gap / safe_lower), torch.zeros_like(lower)
    )
    sublayer = torch.clamp(torch.minimum(y2, y_v) - y1, min=0.0)
    return log_weight, sublayer
