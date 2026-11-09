"""Static registry of the turbulence closures.

One :class:`TurbulenceModelInfo` per configuration class records what
the rest of the solver needs to know before any field exists: which
variables are transported, whether the closure reads the wall distance
or ``grad(U)``, and which term names its equations assemble.
The flow solver set-up and the transport assembly read this table
instead of testing concrete classes.

The calculations live in ``closure.turbulent_viscosity`` and the
``ITurbulenceModel`` implementations under ``transport``. This table
contains only setup metadata.

This module imports only the configuration layer, so a caller can read
the table without pulling in the physics.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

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
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import (
    DEPSILON_EFF,
    DK_EFF,
    DNU_TILDA_EFF,
    EPSILON,
    NU_TILDA,
    FieldName,
    K,
)
from gridfoam.meta.term_names import (
    TermName,
    convection_diffusion_terms,
    cross_diffusion_name,
    destruction_name,
    dilatation_name,
    dissipation_name,
    production_name,
)

# OpenFOAM field name -> ``TurbulenceState`` attribute.
TURBULENCE_FIELDS: Mapping[FieldName, str] = MappingProxyType(
    {
        K: "k",
        EPSILON: "epsilon",
        NU_TILDA: "nu_tilda",
    }
)


@dataclass(frozen=True)
class TurbulenceModelInfo:
    """What the solver must provide to, and may bind on, one closure.

    Attributes
    ----------
    transported : tuple of FieldName
        OpenFOAM names of the fields the model solves, in solve order.
        Empty for laminar and algebraic LES closures.
    needs_wall_distance : bool
        The closure reads ``y`` and the solver must compute it.
    needs_gradient : bool
        The closure reads ``fvc::grad(U)`` when forming ``nut``.
    terms : mapping of EquationName to frozenset of TermName
        Term names each transport equation assembles, keyed by the
        equation name, independently of the transported field name.
        These are the term names an operator-weight mapping may scale.
    """

    transported: tuple[FieldName, ...] = ()
    needs_wall_distance: bool = False
    needs_gradient: bool = False
    terms: Mapping[EquationName, frozenset[TermName]] = field(
        default_factory=lambda: MappingProxyType({})
    )


def _k_terms() -> frozenset[TermName]:
    return convection_diffusion_terms(K, DK_EFF) | {
        production_name(K),
        dilatation_name(K),
        dissipation_name(K),
    }


def _epsilon_terms(*, dilatation: bool) -> frozenset[TermName]:
    terms = convection_diffusion_terms(EPSILON, DEPSILON_EFF) | {
        production_name(EPSILON),
        dissipation_name(EPSILON),
    }
    if dilatation:
        terms = terms | {dilatation_name(EPSILON)}
    return terms


def _nu_tilda_terms() -> frozenset[TermName]:
    return convection_diffusion_terms(NU_TILDA, DNU_TILDA_EFF) | {
        production_name(NU_TILDA),
        cross_diffusion_name(NU_TILDA),
        destruction_name(NU_TILDA),
    }


_LAMINAR = TurbulenceModelInfo()
_ALGEBRAIC_LES = TurbulenceModelInfo(needs_gradient=True)

TURBULENCE_MODEL_INFO: Mapping[type, TurbulenceModelInfo] = MappingProxyType(
    {
        # -- laminar: nut = 0 ----------------------------------------------
        StokesTurbulence: _LAMINAR,
        GeneralizedNewtonianTurbulence: TurbulenceModelInfo(
            needs_gradient=True
        ),
        # -- RAS: transported closures --------------------------------------
        KEpsilonTurbulence: TurbulenceModelInfo(
            transported=(K, EPSILON),
            terms={
                EquationName.TURBULENT_KINETIC_ENERGY: _k_terms(),
                EquationName.DISSIPATION_RATE: _epsilon_terms(dilatation=True),
            },
        ),
        RealizableKETurbulence: TurbulenceModelInfo(
            transported=(K, EPSILON),
            needs_gradient=True,
            terms={
                EquationName.TURBULENT_KINETIC_ENERGY: _k_terms(),
                EquationName.DISSIPATION_RATE: _epsilon_terms(dilatation=False),
            },
        ),
        SpalartAllmarasTurbulence: TurbulenceModelInfo(
            transported=(NU_TILDA,),
            needs_wall_distance=True,
            terms={EquationName.MODIFIED_VISCOSITY: _nu_tilda_terms()},
        ),
        # -- LES: algebraic nut from grad(U) --------------------------------
        SmagorinskyTurbulence: _ALGEBRAIC_LES,
        WALETurbulence: _ALGEBRAIC_LES,
        SigmaTurbulence: _ALGEBRAIC_LES,
    }
)


def model_info(model: TurbulenceConfig) -> TurbulenceModelInfo:
    """Registry entry of a validated turbulence configuration.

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
    info = TURBULENCE_MODEL_INFO.get(type(model))
    if info is None:
        raise ValueError(
            f"{getattr(model, 'model', model)} is not a registered "
            + "turbulence model"
        )
    return info


def turbulence_enabled(model: TurbulenceConfig) -> bool:
    """``turbulence on``; laminar closures are always enabled.

    Parameters
    ----------
    model : TurbulenceConfig
        Closure whose ``turbulence`` attribute is read when present.

    Returns
    -------
    bool
        ``True`` for an active model, including every laminar closure.
    """
    return bool(getattr(model, "turbulence", True))


def solves_transport(model: TurbulenceConfig) -> bool:
    """Check whether the model advances any turbulence transport equations.

    Parameters
    ----------
    model : TurbulenceConfig
        Closure looked up in the turbulence registry.

    Returns
    -------
    bool
        ``True`` when the model is active and transports a field.
    """
    return turbulence_enabled(model) and bool(model_info(model).transported)


def transported_terms(
    model: TurbulenceConfig,
) -> dict[EquationName, frozenset[TermName]]:
    """Operator names of the active transport equations, if any.

    Parameters
    ----------
    model : TurbulenceConfig
        Closure whose transport equations are listed.

    Returns
    -------
    dict of EquationName to frozenset of TermName
        Term names of each active equation, empty when there are none.
    """
    if not turbulence_enabled(model):
        return {}
    return dict(model_info(model).terms)
