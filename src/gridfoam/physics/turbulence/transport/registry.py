"""The one table from turbulence configuration to closure.

Adding a closure means writing its :class:`TurbulenceTransport` subclass
(metadata, ``nut`` formula and, if transported, ``correct``) and adding
one line to :data:`TURBULENCE_MODELS`.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.meta.config.property import (
    GeneralizedNewtonianTurbulence,
    KEpsilonTurbulence,
    RealizableKETurbulence,
    SigmaTurbulence,
    SmagorinskyTurbulence,
    SpalartAllmarasTurbulence,
    StokesTurbulence,
    TurbulenceConfig,
    WALETurbulence,
)
from gridfoam.meta.field_names import FieldName
from gridfoam.physics.turbulence.closure import NutInputs
from gridfoam.physics.turbulence.models import (
    TurbulenceModelInfo,
    turbulence_enabled,
)
from gridfoam.physics.turbulence.transport.algebraic import (
    GeneralizedNewtonianTransport,
    LaminarTransport,
    SigmaTransport,
    SmagorinskyTransport,
    WALETransport,
)
from gridfoam.physics.turbulence.transport.base import TurbulenceTransport
from gridfoam.physics.turbulence.transport.ras.k_epsilon import (
    KEpsilonTransport,
    RealizableTransport,
)
from gridfoam.physics.turbulence.transport.ras.spalart_allmaras import (
    SpalartAllmarasTransport,
)

# Each closure narrows its own configuration type.
type ClosureClass = type[TurbulenceTransport[Any]]

TURBULENCE_MODELS: Mapping[type, ClosureClass] = MappingProxyType(
    {
        # -- laminar: nut = 0 ----------------------------------------------
        StokesTurbulence: LaminarTransport,
        GeneralizedNewtonianTurbulence: GeneralizedNewtonianTransport,
        # -- RAS: transported closures --------------------------------------
        KEpsilonTurbulence: KEpsilonTransport,
        RealizableKETurbulence: RealizableTransport,
        SpalartAllmarasTurbulence: SpalartAllmarasTransport,
        # -- LES: algebraic nut from grad(U) --------------------------------
        SmagorinskyTurbulence: SmagorinskyTransport,
        WALETurbulence: WALETransport,
        SigmaTurbulence: SigmaTransport,
    }
)


def closure_class(model: TurbulenceConfig) -> ClosureClass:
    """Closure registered for a validated turbulence configuration.

    Parameters
    ----------
    model : TurbulenceConfig
        Configuration looked up by its concrete class.

    Returns
    -------
    type of TurbulenceTransport
        The closure implementing ``model``.

    Raises
    ------
    ValueError
        ``model`` is not a registered closure.
    """
    closure = TURBULENCE_MODELS.get(type(model))
    if closure is None:
        raise ValueError(
            f"{getattr(model, 'model', model)} is not a registered "
            + "turbulence model"
        )
    return closure


def model_info(model: TurbulenceConfig) -> TurbulenceModelInfo:
    """Return metadata for a validated turbulence configuration.

    Parameters
    ----------
    model : TurbulenceConfig
        Configuration looked up by its concrete class.

    Returns
    -------
    TurbulenceModelInfo
        Transported fields, distance and gradient flags, and term names.

    Raises
    ------
    ValueError
        ``model`` is not a registered closure.
    """
    return closure_class(model).info


def solves_transport(model: TurbulenceConfig) -> bool:
    """Check whether the model advances any turbulence transport equations.

    Parameters
    ----------
    model : TurbulenceConfig
        Closure looked up in the registry.

    Returns
    -------
    bool
        ``True`` when the model is active and transports a field.
    """
    return turbulence_enabled(model) and bool(model_info(model).transported)


def turbulent_viscosity(
    model: TurbulenceConfig,
    nu: CellField,
    *,
    transported: Mapping[FieldName, CellField] | None = None,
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
    transported : mapping of FieldName to CellField, optional
        Transported fields the closure reads, such as ``k`` and
        ``epsilon``.
    delta : Tensor, optional
        LES filter width. Omitted values use ``cubeRootVol`` of the
        cell volume.
    wall_distance : Tensor, optional
        Distance to the nearest wall, for closures that damp with ``y``.
    gradient : Tensor, optional
        ``fvc::grad(U)`` with shape ``(cells, 3, 3)``.

    Returns
    -------
    CellField
        ``nut``, dimension ``dimViscosity``.
    """
    inputs = NutInputs(
        nu,
        {} if transported is None else transported,
        gradient=gradient,
        wall_distance=wall_distance,
        delta=delta,
    )
    return closure_class(model).turbulent_viscosity(model, inputs)
