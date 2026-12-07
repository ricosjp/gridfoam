"""The one table from turbulence configuration to closure.

Adding a closure means writing its ``nut`` formula (an
:class:`~gridfoam.physics.turbulence.eddy_viscosity.IEddyViscosity`), its model
(an ``ITurbulenceModel``, or the shared ``AlgebraicTurbulence``) and one
:class:`~gridfoam.physics.turbulence.closure.TurbulenceClosure`
value, then listing that value in :data:`TURBULENCE_MODELS`.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.meta.config.property import (
    TurbulenceConfig,
)
from gridfoam.meta.field_names import FieldName
from gridfoam.physics.turbulence.algebraic import (
    GENERALIZED_NEWTONIAN,
    SIGMA,
    SMAGORINSKY,
    STOKES,
    WALE,
)
from gridfoam.physics.turbulence.closure import TurbulenceClosure
from gridfoam.physics.turbulence.eddy_viscosity import turbulent_viscosity_field
from gridfoam.physics.turbulence.info import (
    TurbulenceModelInfo,
    turbulence_enabled,
)
from gridfoam.physics.turbulence.interfaces import NutInputs
from gridfoam.physics.turbulence.ras.k_epsilon import (
    K_EPSILON,
    REALIZABLE_KE,
)
from gridfoam.physics.turbulence.ras.k_omega_sst import K_OMEGA_SST
from gridfoam.physics.turbulence.ras.spalart_allmaras import (
    SPALART_ALLMARAS,
)

TURBULENCE_MODELS: Mapping[type, TurbulenceClosure[Any]] = MappingProxyType(
    {
        closure.config_type: closure
        for closure in (
            # -- laminar: nut = 0 ------------------------------------------
            STOKES,
            GENERALIZED_NEWTONIAN,
            # -- RAS: transported closures ----------------------------------
            K_EPSILON,
            REALIZABLE_KE,
            K_OMEGA_SST,
            SPALART_ALLMARAS,
            # -- LES: algebraic nut from grad(U) ----------------------------
            SMAGORINSKY,
            WALE,
            SIGMA,
        )
    }
)


def closure_of(model: TurbulenceConfig) -> TurbulenceClosure[Any]:
    """Closure registered for a validated turbulence configuration.

    Parameters
    ----------
    model : TurbulenceConfig
        Configuration looked up by its concrete class.

    Returns
    -------
    TurbulenceClosure
        The factory of the closure implementing ``model``.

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
    return closure_of(model).info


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
    """Cell-centered turbulent kinematic viscosity ``nut``.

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
    closure = closure_of(model)
    eddy = closure.eddy_viscosity(closure.narrow(model))
    return turbulent_viscosity_field(model, eddy, inputs)
