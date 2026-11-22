"""Wall-law mathematics shared by the wall-function conditions.

Layer integrals and the OpenFOAM viscous-sublayer edge, ``y+`` from ``k``,
the layer means of the velocity and Jayatilleke thermal laws with the
wall ``nut`` and ``alphat`` they imply, and Spalding's law. The
functions read tensors only; reading fields on a patch stays in
:mod:`gridfoam.boundary.conditions.wall`.

Every quantity is evaluated on one cut face from its adjacent cell, the
axial distance to the wall hit and the triangle normal. No neighbouring
cells are read, so thin bodies and narrow gaps need no special handling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from gridfoam.utils.safe import rootvsmall_like, small_like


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


@dataclass(frozen=True)
class WallLayer:
    """Near-wall layer quantities of each wall face.

    Attributes
    ----------
    nu : Tensor
        Positive molecular viscosity of the adjacent cell.
    k : Tensor
        Nonnegative turbulent kinetic energy of the adjacent cell.
    u_k : Tensor
        Velocity scale ``Cmu^(1/4) sqrt(k)``.
    log_weight : Tensor
        Integral of ``1/y`` over the log-layer part of the cell.
    sublayer : Tensor
        Length of the cell inside the viscous sublayer.
    weight : Tensor
        ``|Sf| c (y2 - y1)``, the measure a cell average divides by.
    """

    nu: Tensor
    k: Tensor
    u_k: Tensor
    log_weight: Tensor
    sublayer: Tensor
    weight: Tensor


def weighted_cell_mean(total: Tensor, weight: Tensor) -> tuple[Tensor, Tensor]:
    """Divide summed face integrals by their summed weight.

    Parameters
    ----------
    total : Tensor
        Weighted face integrals summed per cell, ``[C]``.
    weight : Tensor
        Face weights summed per cell, ``[C]``.

    Returns
    -------
    tuple of Tensor
        Cell means, zero without weight, and the mask of weighted cells.
    """
    has_wall = weight > 0
    safe = torch.where(has_wall, weight, torch.ones_like(weight))
    mean = torch.where(has_wall, total / safe, torch.zeros_like(total))
    return mean, has_wall


def y_plus_from_k(
    nu: Tensor, k: Tensor, distance: Tensor, cmu: float
) -> Tensor:
    """Dimensionless wall distance: Cmu^(1/4) sqrt(k) y / nu."""
    return (
        cmu**0.25 * distance * torch.sqrt(k) / torch.maximum(nu, small_like(nu))
    )


def mean_u_plus(
    lower: Tensor, upper: Tensor, *, kappa: float, E: float
) -> Tensor:
    """Mean of the two-layer wall law over ``[lower, upper]`` in wall units.

    The law is ``u+ = y+`` below ``y+_lam`` and ``ln(E y+) / kappa``
    above it; the two meet at ``y+_lam``. A zero-width interval returns
    the law at ``lower``.

    Parameters
    ----------
    lower : Tensor
        Near end of the interval, ``y1+ >= 0``.
    upper : Tensor
        Far end of the interval, ``y2+ >= y1+``.
    kappa : float
        The von Karman constant.
    E : float
        Log-law roughness constant.

    Returns
    -------
    Tensor
        Mean ``u+`` over the interval.
    """
    edge = y_plus_laminar(kappa=kappa, E=E, like=lower)
    return _mean_two_layer(
        lower,
        upper,
        edge=edge,
        slope=1.0,
        log_scale=1.0,
        offset=0.0,
        kappa=kappa,
        E=E,
    )


def mean_t_plus(
    lower: Tensor,
    upper: Tensor,
    *,
    pr: Tensor,
    prt: Tensor,
    kappa: float,
    E: float,
) -> Tensor:
    """Mean of Jayatilleke's thermal wall law over ``[lower, upper]``.

    The law is ``T+ = Pr y+`` below the thermal sublayer edge and
    ``Prt (ln(E y+) / kappa + P)`` above it, with Jayatilleke's ``P``;
    the two meet at the edge. A zero-width interval returns the law at
    ``lower``.

    Parameters
    ----------
    lower : Tensor
        Near end of the interval, ``y1+ >= 0``.
    upper : Tensor
        Far end of the interval, ``y2+ >= y1+``.
    pr : Tensor
        Molecular Prandtl number.
    prt : Tensor
        Turbulent Prandtl number.
    kappa : float
        The von Karman constant.
    E : float
        Log-law roughness constant.

    Returns
    -------
    Tensor
        Mean ``T+`` over the interval.
    """
    prat = pr / prt
    jay = jayatilleke_p(prat)
    edge = y_plus_thermal(kappa, E, jay, prat, lower)
    return _mean_two_layer(
        lower,
        upper,
        edge=edge,
        slope=pr,
        log_scale=prt,
        offset=prt * jay,
        kappa=kappa,
        E=E,
    )


def _mean_two_layer(
    lower: Tensor,
    upper: Tensor,
    *,
    edge: Tensor,
    slope: Tensor | float,
    log_scale: Tensor | float,
    offset: Tensor | float,
    kappa: float,
    E: float,
) -> Tensor:
    """Mean of ``slope y`` below ``edge`` and the log law above it.

    The log law is ``log_scale ln(E y) / kappa + offset``. Both branches
    must meet at ``edge`` for the mean to be the integral of one profile.
    """
    # Viscous part: the integral of slope y over [lower, min(upper, edge)].
    viscous = (
        0.5
        * (torch.minimum(upper, edge) ** 2 - torch.minimum(lower, edge) ** 2)
        * slope
    )
    # Log part between max(lower, edge) and upper.
    start = torch.maximum(lower, edge)
    logged = upper > start
    safe_upper = torch.where(logged, upper, edge)
    safe_start = torch.where(logged, start, edge)

    def primitive(y: Tensor) -> Tensor:
        return log_scale * y * (torch.log(E * y) - 1.0) / kappa + offset * y

    log = torch.where(
        logged,
        primitive(safe_upper) - primitive(safe_start),
        torch.zeros_like(upper),
    )
    width = upper - lower
    wide = width > 0
    safe_width = torch.where(wide, width, torch.ones_like(width))
    # Zero width: the law at the point itself.
    above = lower > edge
    safe_point = torch.where(above, lower, edge)
    point = torch.where(
        above,
        log_scale * torch.log(E * safe_point) / kappa + offset,
        slope * lower,
    )
    return torch.where(wide, (viscous + log) / safe_width, point)


def layer_nut(
    nu: Tensor,
    u_k: Tensor,
    *,
    centre: Tensor,
    lower: Tensor,
    upper: Tensor,
    kappa: float,
    E: float,
) -> Tensor:
    """Wall ``nut`` that matches the wall law averaged over the cell.

    A finite-volume cell value is the mean over the cell, not the value
    at its centre. The wall flux ``(nu + nut) U_P / y_c`` therefore
    reproduces the wall shear ``u_k^2`` when ``U_P`` is the wall law
    averaged over ``[lower, upper]``, so ``nu + nut = nu y_c+ / mean(u+)``.
    A zero-width interval recovers OpenFOAM ``nutkWallFunction``. ``nut``
    is negative when the centre lies closer to the wall than the cell
    mean does; ``nu + nut`` stays positive.

    Parameters
    ----------
    nu : Tensor
        Positive molecular kinematic viscosity on each wall face.
    u_k : Tensor
        Velocity scale ``Cmu^(1/4) sqrt(k)``.
    centre : Tensor
        Wall-normal distance of the adjacent cell centre.
    lower : Tensor
        Near end of the cell's wall-normal extent.
    upper : Tensor
        Far end of the cell's wall-normal extent.
    kappa : float
        The von Karman constant.
    E : float
        Log-law roughness constant.

    Returns
    -------
    Tensor
        Wall eddy viscosity, zero when ``u_k`` is zero.
    """
    scale = u_k / nu
    mean = mean_u_plus(lower * scale, upper * scale, kappa=kappa, E=E)
    moving = mean > 0
    safe_mean = torch.where(moving, mean, torch.ones_like(mean))
    ratio = centre * scale / safe_mean
    return torch.where(moving, nu * (ratio - 1.0), torch.zeros_like(nu))


def layer_alphat(
    nu: Tensor,
    u_k: Tensor,
    *,
    centre: Tensor,
    lower: Tensor,
    upper: Tensor,
    pr: Tensor,
    prt: Tensor,
    kappa: float,
    E: float,
) -> Tensor:
    """Wall ``alphat`` that matches the thermal law averaged over the cell.

    The thermal counterpart of :func:`layer_nut`: the wall flux
    ``(nu/Pr + alphat) (T_w - T_P) / y_c`` carries the wall heat flux when
    ``T_P`` is Jayatilleke's law averaged over ``[lower, upper]``, so
    ``nu/Pr + alphat = nu y_c+ / mean(T+)``. A zero-width interval
    recovers OpenFOAM ``alphatJayatillekeWallFunction``: zero inside the
    thermal sublayer and ``nu (y+ / (Prt (ln(E y+)/kappa + P)) - 1/Pr)``
    above it. ``alphat`` is negative when the centre lies closer to the
    wall than the cell mean does; ``nu/Pr + alphat`` stays positive.

    Parameters
    ----------
    nu : Tensor
        Positive molecular kinematic viscosity on each wall face.
    u_k : Tensor
        Velocity scale ``Cmu^(1/4) sqrt(k)``.
    centre : Tensor
        Wall-normal distance of the adjacent cell centre.
    lower : Tensor
        Near end of the cell's wall-normal extent.
    upper : Tensor
        Far end of the cell's wall-normal extent.
    pr : Tensor
        Molecular Prandtl number.
    prt : Tensor
        Turbulent Prandtl number.
    kappa : float
        The von Karman constant.
    E : float
        Log-law roughness constant.

    Returns
    -------
    Tensor
        Wall turbulent thermal diffusivity, zero when ``u_k`` is zero.
    """
    scale = u_k / nu
    mean = mean_t_plus(
        lower * scale, upper * scale, pr=pr, prt=prt, kappa=kappa, E=E
    )
    moving = mean > 0
    safe_mean = torch.where(moving, mean, torch.ones_like(mean))
    ratio = centre * scale / safe_mean
    return torch.where(moving, nu * (ratio - 1.0 / pr), torch.zeros_like(nu))


def jayatilleke_p(prat: Tensor) -> Tensor:
    """Jayatilleke smoothing ``P(Pr/Prt)``."""
    return 9.24 * (prat**0.75 - 1.0) * (1.0 + 0.28 * torch.exp(-0.007 * prat))


def y_plus_thermal(
    kappa: float,
    e_coeff: float,
    jay: Tensor,
    prat: Tensor,
    like: Tensor,
) -> Tensor:
    """Thermal sublayer edge ``y+`` of the Jayatilleke wall function."""
    ypt = like.new_tensor(11.0)
    for _ in range(10):
        f = ypt - (torch.log(e_coeff * ypt) / kappa + jay) / prat
        df = 1.0 - 1.0 / (ypt * kappa * prat)
        ypt = torch.clamp(ypt - f / df, min=1.0e-6)
    return ypt


def spalding_u_tau(
    speed: Tensor,
    distance: Tensor,
    nu: Tensor,
    *,
    kappa: float = 0.41,
    E: float = 9.8,
    n_iterations: int = 25,
    tolerance: float = 0.01,
    nut: Tensor | None = None,
) -> Tensor:
    """Friction velocity of the Spalding law, OpenFOAM ``calcUTau``.

    Cold starts from a laminar seed can need more than OpenFOAM's default
    ten Newton steps before ``kappa u+`` leaves the ``exp`` overflow
    clamp, so the default iteration count is 25.
    """
    grad = speed / distance
    floor = rootvsmall_like(speed)
    seed = torch.zeros_like(speed) if nut is None else nut
    ut = torch.sqrt(torch.clamp((seed + nu) * grad, min=0.0))
    active = ut > floor
    for _ in range(n_iterations):
        if not active.any():
            break
        ut_safe = torch.clamp(ut, min=floor)
        ku = torch.clamp(kappa * speed / ut_safe, max=50.0)
        fk = torch.exp(ku) - 1.0 - ku * (1.0 + 0.5 * ku)
        residual = (
            -ut * distance / nu + speed / ut_safe + (fk - ku**3 / 6.0) / E
        )
        derivative = (
            distance / nu + speed / ut_safe**2 + ku * fk / (E * ut_safe)
        )
        updated = torch.clamp(ut + residual / derivative, min=0.0)
        err = torch.abs((ut - updated) / ut_safe)
        ut = torch.where(active, updated, ut)
        active = active & (ut > floor) & (err > tolerance)
    return ut


def spalding_nut(
    speed: Tensor,
    distance: Tensor,
    nu: Tensor,
    nut: Tensor,
    *,
    kappa: float,
    e_coeff: float,
    n_iterations: int,
    tolerance: float,
) -> Tensor:
    """OpenFOAM ``calcNut`` from ``calcUTau``."""
    grad = speed / distance
    floor = rootvsmall_like(speed)
    ut = spalding_u_tau(
        speed,
        distance,
        nu,
        kappa=kappa,
        E=e_coeff,
        n_iterations=n_iterations,
        tolerance=tolerance,
        nut=nut,
    )
    return torch.clamp(ut**2 / torch.clamp(grad, min=floor) - nu, min=0.0)
