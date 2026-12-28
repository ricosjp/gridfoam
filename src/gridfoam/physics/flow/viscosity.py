"""Incompressible laminar viscosity.

The formulas follow OpenFOAM 2412 ``viscosityModel``. The strain rate is
``sqrt(2)*mag(symm(fvc::grad(U)))``. An Arrhenius model multiplies that
base viscosity by ``exp(-alpha*(T - Talpha))`` once per evaluation.
``Arrhenius<Newtonian>`` multiplies the stored viscosity again on
every ``correct()``.  Other Arrhenius models rebuild the base
viscosity first, then multiply the factor once.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.fv.operators.grad import grad
from gridfoam.meta.config.property import (
    ArrheniusBase,
    ArrheniusFactor,
    ArrheniusTransportConfig,
    BirdCarreauCoeffs,
    CassonCoeffs,
    ConstantStrainFunction,
    CrossPowerLawCoeffs,
    GeneralizedNewtonianTurbulence,
    HerschelBulkleyCoeffs,
    NewtonianCoeffs,
    PolynomialStrainFunction,
    PowerLawTransportConfig,
    StrainFunction,
    StrainRateFunctionTransportConfig,
    TransportConfig,
    TurbulenceConfig,
)
from gridfoam.meta.field_names import NU, VELOCITY, FieldName, field_name
from gridfoam.utils.dimensions import (
    assert_compatible,
    dimTemperature,
    dimVelocity,
    dimViscosity,
)
from gridfoam.utils.safe import small_like, vsmall_like


def strain_rate(gradient: Float[Tensor, " C 3 3"]) -> Float[Tensor, " C"]:
    """Scalar strain-rate magnitude used by viscosity models.

    Returns ``sqrt(2) * |symm(grad(U))|`` at each cell (OpenFOAM
    ``viscosityModel::strainRate``).

    Parameters
    ----------
    gradient : Tensor
        Velocity gradient with shape ``(cells, 3, 3)``. The last axis is
        the derivative direction, so entry ``(i, j)`` is ``dU_i/dx_j``.

    Returns
    -------
    Tensor
        Strain rate at each cell, shape ``(cells,)``; zero without strain.
    """
    symmetric = 0.5 * (gradient + gradient.transpose(-1, -2))
    s2 = 2.0 * torch.sum(symmetric * symmetric, dim=(-2, -1))
    # sqrt has an infinite slope at zero; keep the gradient finite there.
    positive = s2 > 0
    safe = torch.where(positive, s2, torch.ones_like(s2))
    return torch.where(positive, torch.sqrt(safe), torch.zeros_like(s2))


def viscosity_from_fields(
    model: TransportConfig,
    fields: Mapping[FieldName, CellField],
    *,
    gradient: Callable[[CellField], Tensor],
    previous: CellField | None = None,
) -> CellField:
    """Evaluate transport with the configured gradient and temperature field.

    Only rate-dependent laws need a velocity gradient. An absent Arrhenius
    temperature leaves the base or stored viscosity unscaled.
    """
    velocity = fields[VELOCITY]
    temperature = None
    if isinstance(model, ArrheniusTransportConfig):
        temperature = fields.get(field_name(model.arrhenius.field))
    return kinematic_viscosity(
        model,
        velocity,
        gradient=gradient(velocity) if model.needs_rate else None,
        temperature=temperature,
        previous=previous,
    )


def kinematic_viscosity(
    model: TransportConfig,
    velocity: CellField,
    *,
    gradient: Float[Tensor, " C 3 3"] | None = None,
    temperature: CellField | None = None,
    previous: CellField | None = None,
) -> CellField:
    """Cell-centered laminar kinematic viscosity.

    Parameters
    ----------
    model : TransportConfig
        Incompressible ``transportModel``.
    velocity : CellField
        Vector velocity. Its boundary must already be corrected when a
        model evaluates the strain rate and ``gradient`` is omitted.
    gradient : Tensor, optional
        ``fvc::grad(U)`` with shape ``(cells, 3, 3)``. Omitted gradients
        use ``Gauss linear``.
    temperature : CellField, optional
        Scalar field named by an Arrhenius model, ``T`` by default.
        A missing field leaves the base viscosity unchanged.
    previous : CellField, optional
        Stored viscosity. ``Arrhenius<Newtonian>`` multiplies this by
        the temperature factor, because that base ``correct()`` does
        not rebuild ``nu``. Other models ignore it and start again
        from the base viscosity.

    Returns
    -------
    CellField
        Kinematic viscosity ``nu``, dimension ``dimViscosity``.
    """
    if velocity.component_shape != (3,):
        raise ValueError("laminar viscosity requires a vector velocity")
    assert_compatible(velocity.dimension, dimVelocity, "velocity")
    like = velocity.data.new_empty(velocity.grid.num_cells)
    if not isinstance(model, ArrheniusTransportConfig):
        rate = _strain_rate(velocity, gradient) if model.needs_rate else None
        nu = _base_nu(model, rate, like)
        return CellField(velocity.grid, nu, name=NU, dimension=dimViscosity)
    if model.rescales_stored and previous is not None:
        if previous.data.shape != like.shape:
            raise ValueError(
                "stored Arrhenius viscosity must be one value per cell"
            )
        nu = previous.data
    else:
        rate = _strain_rate(velocity, gradient) if model.needs_rate else None
        nu = _base_nu(model.base, rate, like)
    nu = _arrhenius(model.arrhenius, nu, velocity, temperature)
    return CellField(velocity.grid, nu, name=NU, dimension=dimViscosity)


def _strain_rate(
    velocity: CellField, gradient: Float[Tensor, " C 3 3"] | None
) -> Float[Tensor, " C"]:
    if gradient is None:
        gradient = grad(velocity)
    cells = velocity.grid.num_cells
    if gradient.shape[0] != cells:
        raise ValueError(f"velocity gradient must have shape ({cells}, 3, 3)")
    return strain_rate(gradient)


def _base_nu(
    model: ArrheniusBase
    | PowerLawTransportConfig
    | StrainRateFunctionTransportConfig,
    rate: Float[Tensor, " C"] | None,
    like: Float[Tensor, " C"],
) -> Float[Tensor, " C"]:
    match model:
        case NewtonianCoeffs():
            return like.new_full((), model.nu).expand_as(like)
        case BirdCarreauCoeffs():
            return _bird_carreau(model, _require_rate(rate))
        case CrossPowerLawCoeffs():
            return _cross_power_law(model, _require_rate(rate))
        case PowerLawTransportConfig():
            return _power_law(model, _require_rate(rate))
        case HerschelBulkleyCoeffs():
            return _herschel_bulkley(model, _require_rate(rate))
        case CassonCoeffs():
            return _casson(model, _require_rate(rate))
        case StrainRateFunctionTransportConfig():
            return _strain_function(model.function, rate, like)


def _require_rate(rate: Float[Tensor, " C"] | None) -> Float[Tensor, " C"]:
    if rate is None:
        raise ValueError("this transportModel requires the strain rate")
    return rate


def _bird_carreau(
    model: BirdCarreauCoeffs,
    rate: Float[Tensor, " C"],
) -> Float[Tensor, " C"]:
    k = rate.new_full((), model.k)
    a = rate.new_full((), model.a)
    n = rate.new_full((), model.n)
    nu0 = rate.new_full((), model.nu0)
    nu_inf = rate.new_full((), model.nu_inf)
    group = 1.0 + torch.pow(k * rate, a)
    exponent = (n - 1.0) / a
    return nu_inf + (nu0 - nu_inf) * torch.pow(group, exponent)


def _cross_power_law(
    model: CrossPowerLawCoeffs,
    rate: Float[Tensor, " C"],
) -> Float[Tensor, " C"]:
    nu0 = rate.new_full((), model.nu0)
    nu_inf = rate.new_full((), model.nu_inf)
    m = rate.new_full((), model.m)
    n = rate.new_full((), model.n)
    return (nu0 - nu_inf) / (1.0 + torch.pow(m * rate, n)) + nu_inf


def _power_law(
    model: PowerLawTransportConfig,
    rate: Float[Tensor, " C"],
) -> Float[Tensor, " C"]:
    argument = torch.maximum(rate, small_like(rate))
    k = rate.new_full((), model.k)
    n = rate.new_full((), model.n)
    raw = k * torch.pow(argument, n - 1.0)
    return torch.clamp(
        raw,
        min=rate.new_full((), model.nu_min),
        max=rate.new_full((), model.nu_max),
    )


def _herschel_bulkley(
    model: HerschelBulkleyCoeffs,
    rate: Float[Tensor, " C"],
) -> Float[Tensor, " C"]:
    limited = torch.maximum(rate, vsmall_like(rate))
    tau0 = rate.new_full((), model.tau0)
    k = rate.new_full((), model.k)
    n = rate.new_full((), model.n)
    raw = (tau0 + k * torch.pow(limited, n)) / limited
    return torch.minimum(rate.new_full((), model.nu0), raw)


def _casson(
    model: CassonCoeffs,
    rate: Float[Tensor, " C"],
) -> Float[Tensor, " C"]:
    limited = torch.maximum(rate, vsmall_like(rate))
    tau0 = rate.new_full((), model.tau0)
    m = rate.new_full((), model.m)
    raw = torch.square(torch.sqrt(tau0 / limited) + torch.sqrt(m))
    return torch.clamp(
        raw,
        min=rate.new_full((), model.nu_min),
        max=rate.new_full((), model.nu_max),
    )


def _strain_function(
    function: StrainFunction,
    rate: Float[Tensor, " C"] | None,
    like: Float[Tensor, " C"],
) -> Float[Tensor, " C"]:
    match function:
        case ConstantStrainFunction():
            value = like.new_full((), function.value)
            return value.expand_as(like)
        case PolynomialStrainFunction():
            total = like.new_zeros(like.shape)
            sample = _require_rate(rate)
            for coeff, exponent in function.coeffs:
                weight = sample.new_full((), float(coeff))
                power = sample.new_full((), float(exponent))
                total = total + weight * torch.pow(sample, power)
            return total


def _arrhenius(
    model: ArrheniusFactor,
    nu: Float[Tensor, " C"],
    velocity: CellField,
    temperature: CellField | None,
) -> Float[Tensor, " C"]:
    if temperature is None:
        return nu
    if temperature.name not in ("", model.field):
        raise ValueError(
            f"Arrhenius model reads {model.field!r}, "
            + f"got {temperature.name!r}"
        )
    if temperature.data.shape != (velocity.grid.num_cells,):
        raise ValueError("Arrhenius field must be a scalar cell field")
    assert_compatible(temperature.dimension, dimTemperature, model.field)
    alpha = temperature.data.new_full((), model.alpha)
    t_alpha = temperature.data.new_full((), model.t_alpha)
    factor = torch.exp(-alpha * (temperature.data - t_alpha))
    return nu * factor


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
        return kinematic_viscosity(model.viscosity, velocity, gradient=gradient)
    return nu
