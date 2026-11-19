"""Incompressible turbulent viscosity.

``nut`` follows OpenFOAM 2412 ``correctNut``. The transport equations live
in :mod:`gridfoam.physics.turbulence.transport`. Laminar models and
``turbulence off`` leave ``nut`` at zero.

``turbulent_viscosity`` selects the model and calls its formula directly.
Inputs stay as fields and tensors throughout the calculation.
"""

from __future__ import annotations

import math

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.meta.config.property import (
    ArrheniusNewtonianTransportConfig,
    GeneralizedNewtonianTurbulence,
    KEpsilonTurbulence,
    RealizableKETurbulence,
    SigmaTurbulence,
    SmagorinskyTurbulence,
    SpalartAllmarasTurbulence,
    TurbulenceConfig,
    WALETurbulence,
)
from gridfoam.meta.field_names import EPSILON, NU_TILDA, NUT, FieldName, K
from gridfoam.physics.flow.viscosity import kinematic_viscosity
from gridfoam.physics.turbulence._tensor import (
    dev_symm,
    double_dot,
    mag_sqr,
    skew,
    symm,
)
from gridfoam.physics.turbulence.models import (
    turbulence_enabled,
)
from gridfoam.utils.dimensions import (
    assert_compatible,
    dimTurbulentDissipationRate,
    dimTurbulentKineticEnergy,
    dimViscosity,
)
from gridfoam.utils.safe import great_like, small_like


# ---------------------------------------------------------------------------
# Eddy viscosity
# ---------------------------------------------------------------------------
def turbulent_viscosity(
    model: TurbulenceConfig,
    nu: CellField,
    *,
    k: CellField | None = None,
    epsilon: CellField | None = None,
    nu_tilda: CellField | None = None,
    delta: Float[Tensor, " C"] | None = None,
    wall_distance: Float[Tensor, " C"] | None = None,
    gradient: Float[Tensor, " C 3 3"] | None = None,
) -> CellField:
    """Cell-centred turbulent kinematic viscosity ``nut``.

    Parameters
    ----------
    model : TurbulenceConfig
        Incompressible turbulence model.
    nu : CellField
        Molecular kinematic viscosity.
    k : CellField, optional
        Turbulent kinetic energy used by the selected closure.
    epsilon : CellField, optional
        Dissipation rate used by the selected closure.
    nu_tilda : CellField, optional
        Modified viscosity used by the selected closure.
    delta : Tensor, optional
        LES filter width. Omitted values use ``cubeRootVol`` of the
        cell volume.
    wall_distance : Tensor, optional
        Distance to the nearest wall, required by closures that damp
        with ``y``.
    gradient : Tensor, optional
        ``fvc::grad(U)`` with shape ``(cells, 3, 3)``.

    Returns
    -------
    CellField
        ``nut``, dimension ``dimViscosity``.
    """
    for field, dimension, name in (
        (nu, dimViscosity, "nu"),
        (k, dimTurbulentKineticEnergy, "k"),
        (epsilon, dimTurbulentDissipationRate, "epsilon"),
        (nu_tilda, dimViscosity, "nuTilda"),
    ):
        if field is not None:
            assert_compatible(field.dimension, dimension, name)
    if not turbulence_enabled(model):
        values = nu.data.new_zeros(nu.grid.num_cells)
    else:
        match model:
            case KEpsilonTurbulence():
                cmu = nu.data.new_full((), model.Cmu)
                kinetic_energy = _require_field(k, K).data
                dissipation = _require_field(epsilon, EPSILON).data
                values = cmu * kinetic_energy * kinetic_energy / dissipation
            case RealizableKETurbulence():
                values = _realizable(
                    model,
                    _require_field(k, K),
                    _require_field(epsilon, EPSILON),
                    gradient,
                )
            case SpalartAllmarasTurbulence():
                cv1 = nu.data.new_full((), model.Cv1)
                values = _spalart(cv1, nu, nu_tilda)
            case SmagorinskyTurbulence():
                values = _smagorinsky(model, _delta(delta, nu), gradient)
            case WALETurbulence():
                values = _wale(model, _delta(delta, nu), gradient)
            case SigmaTurbulence():
                width = _delta(delta, nu)
                coeff = width.new_full((), model.Csigma)
                values = (
                    width * width * _ssigma(_require_gradient(gradient), coeff)
                )
            case _:
                values = nu.data.new_zeros(nu.grid.num_cells)
    return _viscosity_cell_field(nu, values)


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


def _realizable(
    model: RealizableKETurbulence,
    k: CellField,
    epsilon: CellField,
    gradient: Float[Tensor, " C 3 3"] | None,
) -> Float[Tensor, " C"]:
    grad = _require_gradient(gradient)
    strain = dev_symm(grad)
    s2 = 2.0 * mag_sqr(strain)
    mag_s = torch.sqrt(s2)
    product = torch.matmul(strain, strain)
    triple = double_dot(product, strain)
    floor = small_like(s2)
    w = (2.0 * math.sqrt(2.0)) * triple / (mag_s * s2 + floor)
    phis = torch.acos(torch.clamp(math.sqrt(6.0) * w, -1.0, 1.0)) / 3.0
    as_ = math.sqrt(6.0) * torch.cos(phis)
    us = torch.sqrt(s2 / 2.0 + mag_sqr(skew(grad)))
    a0 = k.data.new_full((), model.A0)
    cmu = 1.0 / (a0 + as_ * us * k.data / epsilon.data)
    return cmu * k.data * k.data / epsilon.data


def _spalart(
    cv1: Tensor, nu: CellField, nu_tilda: CellField | None
) -> Float[Tensor, " C"]:
    tilde = _require_field(nu_tilda, NU_TILDA).data
    # Same guard as the transport equation, so nu -> 0 cannot give NaN.
    chi = tilde / torch.maximum(nu.data, small_like(nu.data))
    chi3 = chi * chi * chi
    fv1 = chi3 / (chi3 + cv1**3)
    return tilde * fv1


def _smagorinsky(
    model: SmagorinskyTurbulence,
    delta: Float[Tensor, " C"],
    gradient: Float[Tensor, " C 3 3"] | None,
) -> Float[Tensor, " C"]:
    """Smagorinsky eddy viscosity from local equilibrium ``k``.

    Solves the algebraic equilibrium for subgrid kinetic energy, then
    returns ``Ck * delta * sqrt(k)`` (OpenFOAM ``Smagorinsky``).
    """
    grad = _require_gradient(gradient)
    strain = symm(grad)
    trace = torch.diagonal(strain, dim1=-2, dim2=-1).sum(dim=-1)
    eye = torch.eye(3, dtype=grad.dtype, device=grad.device)
    deviator = strain - trace[:, None, None] * eye / 3.0
    ce = delta.new_full((), model.ce)
    ck = delta.new_full((), model.ck)
    a = ce / delta
    b = (2.0 / 3.0) * trace
    c = 2.0 * ck * delta * double_dot(deviator, strain)
    root = (-b + torch.sqrt(torch.square(b) + 4.0 * a * c)) / (2.0 * a)
    return ck * delta * torch.sqrt(torch.square(root))


def _wale(
    model: WALETurbulence,
    delta: Float[Tensor, " C"],
    gradient: Float[Tensor, " C 3 3"] | None,
) -> Float[Tensor, " C"]:
    grad = _require_gradient(gradient)
    sd = dev_symm(torch.matmul(grad, grad))
    mag_sd = mag_sqr(sd)
    mag_s = mag_sqr(symm(grad))
    denom = torch.square(
        torch.pow(mag_s, 2.5) + torch.pow(mag_sd, 1.25)
    ) + small_like(mag_s)
    ck = delta.new_full((), model.ck)
    cw = delta.new_full((), model.Cw)
    k = torch.square(cw * cw * delta / ck) * (torch.pow(mag_sd, 3) / denom)
    return ck * delta * torch.sqrt(torch.clamp(k, min=0.0))


def _ssigma(
    grad: Float[Tensor, " C 3 3"], coeff: Tensor
) -> Float[Tensor, " C"]:
    """Sigma-model differential operator on the velocity gradient.

    Builds invariants of ``grad(U)^T grad(U)`` and returns the Nicoud
    sigma measure used as an LES strain-rate factor, with ``GREAT``
    clamps (OpenFOAM ``DESModel::Ssigma``).
    """
    great = great_like(grad)
    raw = torch.matmul(grad.transpose(-1, -2), grad)
    g = torch.clamp(raw, min=-great, max=great)
    i1 = torch.diagonal(g, dim1=-2, dim2=-1).sum(dim=-1)
    gg = torch.matmul(g, g)
    tr_gg = torch.diagonal(gg, dim1=-2, dim2=-1).sum(dim=-1)
    i2 = 0.5 * (i1 * i1 - tr_gg)
    i3 = torch.linalg.det(g)
    eps4 = small_like(i1)
    alpha1 = torch.maximum(i1 * i1 / 9.0 - i2 / 3.0, eps4)
    capped = torch.minimum(i1, great)
    alpha2 = (torch.pow(capped, 3) / 27.0) - i1 * i2 / 6.0 + 0.5 * i3
    ratio = alpha2 / torch.pow(alpha1, 1.5)
    alpha3 = (
        torch.acos(
            torch.clamp(
                ratio, -1.0 + small_like(ratio), 1.0 - small_like(ratio)
            )
        )
        / 3.0
    )
    root = torch.sqrt(alpha1)
    pi_3 = math.pi / 3.0
    sigma1 = torch.sqrt(
        torch.maximum(i1 / 3.0 + 2.0 * root * torch.cos(alpha3), eps4)
    )
    sigma2 = torch.sqrt(
        torch.maximum(i1 / 3.0 - 2.0 * root * torch.cos(pi_3 + alpha3), eps4)
    )
    sigma3 = torch.sqrt(
        torch.maximum(i1 / 3.0 - 2.0 * root * torch.cos(pi_3 - alpha3), eps4)
    )
    return (
        coeff
        * sigma3
        * (sigma1 - sigma2)
        * (sigma2 - sigma3)
        / torch.maximum(sigma1 * sigma1, eps4)
    )


def _require_field(field: CellField | None, name: FieldName) -> CellField:
    if field is None:
        raise ValueError(f"this turbulence model requires {name}")
    return field


def _require_gradient(
    gradient: Float[Tensor, " C 3 3"] | None,
) -> Float[Tensor, " C 3 3"]:
    if gradient is None:
        raise ValueError("this turbulence model requires grad(U) (cells, 3, 3)")
    return gradient


def require_distance(
    wall_distance: Float[Tensor, " C"] | None, nu: CellField
) -> Float[Tensor, " C"]:
    """Wall distance required by a transported turbulence model.

    Parameters
    ----------
    wall_distance : Tensor, optional
        Distance of each cell centre to the nearest wall.
    nu : CellField
        Supplies the mesh size, dtype and device.

    Returns
    -------
    Tensor
        ``wall_distance`` moved onto ``nu``.

    Raises
    ------
    ValueError
        The distance is missing or is not one value per cell.
    """
    if wall_distance is None:
        raise ValueError("this turbulence model requires the wall distance")
    if wall_distance.shape != (nu.grid.num_cells,):
        raise ValueError(
            "wall distance shape must be (nCells,), "
            + f"got {tuple(wall_distance.shape)}"
        )
    return wall_distance.to(dtype=nu.data.dtype, device=nu.data.device)


def _delta(
    delta: Float[Tensor, " C"] | None, nu: CellField
) -> Float[Tensor, " C"]:
    if delta is None:
        return cube_root_vol_delta(nu.grid.cell_volumes)
    if delta.shape != (nu.grid.num_cells,):
        raise ValueError("delta must have one value per cell")
    return delta.to(dtype=nu.data.dtype, device=nu.data.device)


def like_scalar(value: float, like: Tensor) -> Tensor:
    """Broadcast a coefficient onto ``like``.

    Parameters
    ----------
    value : float
        Coefficient copied into every entry.
    like : Tensor
        Tensor that supplies the shape, dtype and device.

    Returns
    -------
    Tensor
        ``value`` expanded to the shape of ``like``.
    """
    return like.new_full(like.shape, value)


def _viscosity_cell_field(
    nu: CellField,
    data: Float[Tensor, " C"],
    name: FieldName = NUT,
) -> CellField:
    return CellField(nu.grid, data, name=name, dimension=dimViscosity)


def molecular_viscosity(
    model: TurbulenceConfig,
    nu: CellField,
    velocity: CellField,
    gradient: Float[Tensor, " C 3 3"] | None,
) -> CellField:
    """Molecular viscosity, including the generalized-Newtonian closure.

    Parameters
    ----------
    model : TurbulenceConfig
        Turbulence model, rebuilding ``nu`` only for generalized
        Newtonian.
    nu : CellField
        Stored molecular viscosity, returned unchanged for other models.
    velocity : CellField
        Velocity used by the generalized-Newtonian strain rate.
    gradient : Tensor or None
        Velocity gradient of shape ``(cells, 3, 3)``, or ``None``.

    Returns
    -------
    CellField
        Molecular kinematic viscosity.
    """
    if isinstance(model, GeneralizedNewtonianTurbulence):
        previous = (
            nu
            if isinstance(model.viscosity, ArrheniusNewtonianTransportConfig)
            else None
        )
        return kinematic_viscosity(
            model.viscosity,
            velocity,
            gradient=gradient,
            previous=previous,
        )
    return nu
