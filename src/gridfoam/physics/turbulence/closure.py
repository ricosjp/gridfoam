"""The turbulent-viscosity contract, its inputs and the algebraic formulas.

``nut`` follows OpenFOAM 2412 ``correctNut``. Each closure class under
:mod:`gridfoam.physics.turbulence.transport` owns its ``nut`` formula and
reads its inputs through :class:`NutInputs`. The algebraic LES formulas
live here; transported RAS formulas sit next to their equations.
Laminar models and ``turbulence off`` leave ``nut`` at zero.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import final, override

import torch
from jaxtyping import Float
from phlower_tensor import PhlowerDimensionTensor
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.meta.config.property import (
    ArrheniusNewtonianTransportConfig,
    GeneralizedNewtonianTurbulence,
    SigmaTurbulence,
    SmagorinskyTurbulence,
    TurbulenceConfig,
    WALETurbulence,
)
from gridfoam.meta.field_names import NUT, FieldName
from gridfoam.physics.flow.viscosity import kinematic_viscosity
from gridfoam.physics.turbulence._tensor import (
    dev_symm,
    double_dot,
    mag_sqr,
    symm,
)
from gridfoam.physics.turbulence.models import turbulence_enabled
from gridfoam.utils.dimensions import assert_compatible, dimViscosity
from gridfoam.utils.safe import great_like, small_like


@dataclass(frozen=True)
class NutInputs:
    """Fields a ``nut`` formula may read.

    Attributes
    ----------
    nu : CellField
        Molecular kinematic viscosity.
    transported : mapping of FieldName to CellField
        Transported turbulence fields by OpenFOAM name.
    gradient : Tensor or None
        ``fvc::grad(U)`` with shape ``(cells, 3, 3)``.
    wall_distance : Tensor or None
        Distance to the nearest wall.
    delta : Tensor or None
        LES filter width; ``None`` uses ``cubeRootVol``.
    """

    nu: CellField
    transported: Mapping[FieldName, CellField]
    gradient: Float[Tensor, " C 3 3"] | None = None
    wall_distance: Float[Tensor, " C"] | None = None
    delta: Float[Tensor, " C"] | None = None

    def field(
        self, name: FieldName, dimension: PhlowerDimensionTensor
    ) -> CellField:
        """Transported field ``name``, checked against ``dimension``.

        Parameters
        ----------
        name : FieldName
            OpenFOAM name of the field.
        dimension : PhlowerDimensionTensor
            Dimension the field must carry.

        Returns
        -------
        CellField
            The stored field.

        Raises
        ------
        ValueError
            The field is missing.
        DimensionMismatchError
            The field has another dimension.
        """
        value = self.transported.get(name)
        if value is None:
            raise ValueError(f"this turbulence model requires {name}")
        assert_compatible(value.dimension, dimension, name)
        return value

    def require_gradient(self) -> Float[Tensor, " C 3 3"]:
        """Velocity gradient, which the formula cannot do without.

        Returns
        -------
        Tensor
            ``grad(U)`` with shape ``(cells, 3, 3)``.

        Raises
        ------
        ValueError
            No gradient was supplied.
        """
        if self.gradient is None:
            raise ValueError(
                "this turbulence model requires grad(U) (cells, 3, 3)"
            )
        return self.gradient

    def filter_width(self) -> Float[Tensor, " C"]:
        """LES filter width, ``cubeRootVol`` when none was supplied.

        Returns
        -------
        Tensor
            One width per cell on the dtype and device of ``nu``.

        Raises
        ------
        ValueError
            ``delta`` is not one value per cell.
        """
        nu = self.nu
        if self.delta is None:
            return cube_root_vol_delta(nu.grid.cell_volumes)
        if self.delta.shape != (nu.grid.num_cells,):
            raise ValueError("delta must have one value per cell")
        return self.delta.to(dtype=nu.data.dtype, device=nu.data.device)


class IEddyViscosity(ABC):
    """The ``nut`` formula of one closure, with its coefficients bound."""

    @abstractmethod
    def evaluate(self, inputs: NutInputs) -> Float[Tensor, " C"]:
        """``nut`` per cell for an active closure.

        Parameters
        ----------
        inputs : NutInputs
            Fields the formula may read.

        Returns
        -------
        Tensor
            ``nut`` per cell.
        """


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
