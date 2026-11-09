"""Spalding wall law and near-wall layer integrals along one face axis.

Every quantity is evaluated on one cut face from its adjacent cell, the
axial distance to the wall hit and the triangle normal. No neighbouring
cells are read, so thin bodies and narrow gaps need no special handling.
"""

from __future__ import annotations

import torch
from torch import Tensor

_EXP_LIMIT = 50.0
_NEWTON_STEPS = 30
_SERIES_LIMIT = 1.0e-2


def spalding_u_plus(y_plus: Tensor, *, kappa: float, E: float) -> Tensor:
    """Invert Spalding's law ``y+(u+)`` for ``u+``.

    ``y+ = u+ + (exp(kappa u+) - 1 - kappa u+ - (kappa u+)^2/2
    - (kappa u+)^3/6) / E`` covers the viscous sublayer and the log
    layer with one formula, so no ``y+`` branch is selected.

    Parameters
    ----------
    y_plus : Tensor
        Nonnegative dimensionless wall distance.
    kappa : float
        The von Karman constant.
    E : float
        Log-law roughness constant.

    Returns
    -------
    Tensor
        ``u+``, equal to ``y+`` as ``y+`` tends to zero.
    """
    y_plus = torch.clamp(y_plus, min=0.0)
    log_guess = torch.log(torch.clamp(E * y_plus, min=1.0)) / kappa
    u_plus = torch.minimum(y_plus, log_guess)
    for _ in range(_NEWTON_STEPS):
        ku = torch.clamp(kappa * u_plus, max=_EXP_LIMIT)
        exponential = torch.exp(ku)
        remainder = exponential - 1.0 - ku - 0.5 * ku**2 - ku**3 / 6.0
        residual = u_plus + remainder / E - y_plus
        slope = 1.0 + kappa * (exponential - 1.0 - ku - 0.5 * ku**2) / E
        # Every root satisfies u+ <= y+ because the remainder is nonnegative.
        u_plus = torch.clamp(u_plus - residual / slope, min=0.0)
        u_plus = torch.minimum(u_plus, y_plus)
    return u_plus


def spalding_eddy_ratio(y_plus: Tensor, *, kappa: float, E: float) -> Tensor:
    """``nut / nu = y+ / u+ - 1`` on Spalding's law.

    Parameters
    ----------
    y_plus : Tensor
        Nonnegative dimensionless wall distance.
    kappa : float
        The von Karman constant.
    E : float
        Log-law roughness constant.

    Returns
    -------
    Tensor
        Nonnegative ratio, zero at ``y+ = 0``.
    """
    u_plus = spalding_u_plus(y_plus, kappa=kappa, E=E)
    ku = torch.clamp(kappa * u_plus, max=_EXP_LIMIT)
    series = ku**4 / 24.0 * (1.0 + ku / 5.0 + ku**2 / 30.0)
    exact = torch.expm1(ku) - ku - 0.5 * ku**2 - ku**3 / 6.0
    remainder = torch.where(ku < _SERIES_LIMIT, series, exact)
    active = u_plus > 0
    safe = torch.where(active, u_plus, torch.ones_like(u_plus))
    ratio = torch.where(active, remainder / (E * safe), torch.zeros_like(safe))
    return torch.clamp(ratio, min=0.0)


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
