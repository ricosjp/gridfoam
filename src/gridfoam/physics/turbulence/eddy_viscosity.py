"""The algebraic turbulent-viscosity formulas.

``nut`` follows OpenFOAM 2412 ``correctNut``. Each closure class under
:mod:`gridfoam.physics.turbulence` owns its ``nut`` formula, implements
:class:`~gridfoam.physics.turbulence.interfaces.IEddyViscosity` and
reads its inputs through
:class:`~gridfoam.physics.turbulence.interfaces.NutInputs`. The algebraic
LES formulas live here; transported RAS formulas sit next to their
equations.
Laminar models and ``turbulence off`` leave ``nut`` at zero.
"""

from __future__ import annotations

import math
from typing import final, override

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.meta.config.property import (
    SigmaTurbulence,
    SmagorinskyTurbulence,
    TurbulenceConfig,
    WALETurbulence,
)
from gridfoam.meta.field_names import NUT
from gridfoam.physics.turbulence._tensor import (
    dev_symm,
    double_dot,
    mag_sqr,
    symm,
)
from gridfoam.physics.turbulence.info import turbulence_enabled
from gridfoam.physics.turbulence.interfaces import IEddyViscosity, NutInputs
from gridfoam.utils.dimensions import assert_compatible, dimViscosity
from gridfoam.utils.safe import great_like, small_like


@final
class ZeroEddyViscosity(IEddyViscosity):
    """Laminar ``nut = 0``."""

    @override
    def evaluate(self, inputs: NutInputs) -> Float[Tensor, " C"]:
        return inputs.nu.data.new_zeros(inputs.nu.grid.num_cells)


@final
class SmagorinskyEddyViscosity(IEddyViscosity):
    """Smagorinsky LES (OpenFOAM ``Smagorinsky``).

    Parameters
    ----------
    config : SmagorinskyTurbulence
        ``Ce`` and ``Ck``.
    """

    def __init__(self, config: SmagorinskyTurbulence) -> None:
        self.config = config

    @override
    def evaluate(self, inputs: NutInputs) -> Float[Tensor, " C"]:
        return smagorinsky_nut(self.config, inputs)


@final
class WaleEddyViscosity(IEddyViscosity):
    """Wall-adapting local eddy-viscosity LES (OpenFOAM ``WALE``).

    Parameters
    ----------
    config : WALETurbulence
        ``Ck`` and ``Cw``.
    """

    def __init__(self, config: WALETurbulence) -> None:
        self.config = config

    @override
    def evaluate(self, inputs: NutInputs) -> Float[Tensor, " C"]:
        return wale_nut(self.config, inputs)


@final
class SigmaEddyViscosity(IEddyViscosity):
    """Nicoud sigma LES (OpenFOAM ``sigma``).

    Parameters
    ----------
    config : SigmaTurbulence
        ``Csigma``.
    """

    def __init__(self, config: SigmaTurbulence) -> None:
        self.config = config

    @override
    def evaluate(self, inputs: NutInputs) -> Float[Tensor, " C"]:
        return sigma_nut(self.config, inputs)


def turbulent_viscosity_field(
    config: TurbulenceConfig, eddy: IEddyViscosity, inputs: NutInputs
) -> CellField:
    """``nut`` field of ``eddy``, zero when ``turbulence`` is switched off.

    Parameters
    ----------
    config : TurbulenceConfig
        Closure settings carrying the ``turbulence`` switch.
    eddy : IEddyViscosity
        Formula of the closure.
    inputs : NutInputs
        Fields the formula may read.

    Returns
    -------
    CellField
        ``nut`` with dimension ``dimViscosity`` and no boundary.
    """
    nu = inputs.nu
    assert_compatible(nu.dimension, dimViscosity, "nu")
    if not turbulence_enabled(config):
        values = nu.data.new_zeros(nu.grid.num_cells)
    else:
        values = eddy.evaluate(inputs)
    return eddy_viscosity_field(nu, values)


def eddy_viscosity_field(nu: CellField, data: Float[Tensor, " C"]) -> CellField:
    """Wrap cell values of ``nut`` as a field on the mesh of ``nu``.

    Parameters
    ----------
    nu : CellField
        Supplies the mesh.
    data : Tensor
        ``nut`` per cell.

    Returns
    -------
    CellField
        ``nut`` with dimension ``dimViscosity``.
    """
    return CellField(nu.grid, data, name=NUT, dimension=dimViscosity)


def smagorinsky_nut(
    model: SmagorinskyTurbulence, inputs: NutInputs
) -> Float[Tensor, " C"]:
    """Smagorinsky eddy viscosity from local equilibrium ``k``.

    Solves the algebraic equilibrium for subgrid kinetic energy, then
    returns ``Ck * delta * sqrt(k)`` (OpenFOAM ``Smagorinsky``).

    Parameters
    ----------
    model : SmagorinskyTurbulence
        ``Ce`` and ``Ck``.
    inputs : NutInputs
        Velocity gradient and filter width.

    Returns
    -------
    Tensor
        ``nut`` per cell.
    """
    grad = inputs.require_gradient()
    delta = inputs.filter_width()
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


def wale_nut(model: WALETurbulence, inputs: NutInputs) -> Float[Tensor, " C"]:
    """WALE eddy viscosity from the traceless square of ``grad(U)``.

    Parameters
    ----------
    model : WALETurbulence
        ``Ck`` and ``Cw``.
    inputs : NutInputs
        Velocity gradient and filter width.

    Returns
    -------
    Tensor
        ``nut`` per cell (OpenFOAM ``WALE``).
    """
    grad = inputs.require_gradient()
    delta = inputs.filter_width()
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


def sigma_nut(model: SigmaTurbulence, inputs: NutInputs) -> Float[Tensor, " C"]:
    """Sigma-model eddy viscosity ``Csigma delta^2 Ssigma``.

    Parameters
    ----------
    model : SigmaTurbulence
        ``Csigma``.
    inputs : NutInputs
        Velocity gradient and filter width.

    Returns
    -------
    Tensor
        ``nut`` per cell (OpenFOAM ``sigma``).
    """
    width = inputs.filter_width()
    coeff = width.new_full((), model.Csigma)
    return width * width * _ssigma(inputs.require_gradient(), coeff)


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
