"""Term names shared by equation assembly and operator weights.

``TermName`` is an assembled equation-term key. It is a
:class:`typing.NewType` wrapper of ``str``: the type checker treats it
as distinct from a plain string and from ``FieldName``, and the
constructor returns that string at runtime. An f-string is a plain
``str``. The builders below wrap it in ``TermName``. Field labels come
from :mod:`gridfoam.meta.field_names`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import NewType

from torch import Tensor

from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import (
    GAMMA_RAD,
    INCIDENT_RADIATION,
    PHI,
    VELOCITY,
    FieldName,
)

TermName = NewType("TermName", str)

# Name of a user-defined equation from the case file. Built-in equations
# use EquationName; EquationKey accepts either.
UserEquationName = NewType("UserEquationName", str)
type EquationKey = EquationName | UserEquationName

# Scalar weight of each named term, keyed by (equation, term). Terms that
# are not listed keep weight one.
type OperatorWeights = Mapping[tuple[EquationKey, TermName], Tensor]


# ---------------------------------------------------------------------------
# Single terms
# ---------------------------------------------------------------------------
def ddt_name(field: FieldName) -> TermName:
    """Time-derivative term, e.g. ``ddt(c)``.

    Parameters
    ----------
    field : FieldName
        Field inside the term name.

    Returns
    -------
    TermName
        ``ddt(field)``.
    """
    return TermName(f"ddt({field})")


def div_name(field: FieldName, flux: FieldName = PHI) -> TermName:
    """Convection term, e.g. ``div(phi, c)``.

    Parameters
    ----------
    field : FieldName
        Convected field.
    flux : FieldName, optional
        Convecting flux, ``phi`` when omitted.

    Returns
    -------
    TermName
        ``div(flux, field)``.
    """
    return TermName(f"div({flux}, {field})")


def laplacian_name(
    field: FieldName, diffusivity: FieldName | None = None
) -> TermName:
    """Diffusion term: ``laplacian(c)`` or ``laplacian(D, c)``.

    Parameters
    ----------
    field : FieldName
        Diffused field.
    diffusivity : FieldName or None, optional
        Diffusivity, omitted from the name when absent.

    Returns
    -------
    TermName
        ``laplacian(field)`` or ``laplacian(diffusivity, field)``.
    """
    if diffusivity is None:
        return TermName(f"laplacian({field})")
    return TermName(f"laplacian({diffusivity}, {field})")


def source_name(field: FieldName) -> TermName:
    """Explicit source term, e.g. ``source(c)``.

    Parameters
    ----------
    field : FieldName
        Field inside the term name.

    Returns
    -------
    TermName
        ``source(field)``.
    """
    return TermName(f"source({field})")


def production_name(field: FieldName) -> TermName:
    """Turbulence production term.

    Parameters
    ----------
    field : FieldName
        Turbulence field inside the term name.

    Returns
    -------
    TermName
        ``production(field)``.
    """
    return TermName(f"production({field})")


def dilatation_name(field: FieldName) -> TermName:
    """Turbulence dilatation term.

    Parameters
    ----------
    field : FieldName
        Turbulence field inside the term name.

    Returns
    -------
    TermName
        ``dilatation(field)``.
    """
    return TermName(f"dilatation({field})")


def dissipation_name(field: FieldName) -> TermName:
    """Turbulence or radiation dissipation term.

    Parameters
    ----------
    field : FieldName
        Field inside the term name.

    Returns
    -------
    TermName
        ``dissipation(field)``.
    """
    return TermName(f"dissipation({field})")


def cross_diffusion_name(field: FieldName) -> TermName:
    """Turbulence cross-diffusion term.

    Parameters
    ----------
    field : FieldName
        Turbulence field inside the term name.

    Returns
    -------
    TermName
        ``crossDiffusion(field)``.
    """
    return TermName(f"crossDiffusion({field})")


def destruction_name(field: FieldName) -> TermName:
    """Turbulence destruction term.

    Parameters
    ----------
    field : FieldName
        Turbulence field inside the term name.

    Returns
    -------
    TermName
        ``destruction(field)``.
    """
    return TermName(f"destruction({field})")


def stress_divergence_name(field: FieldName = VELOCITY) -> TermName:
    """Explicit viscous-stress divergence in momentum.

    Parameters
    ----------
    field : FieldName, optional
        Velocity field inside the term name, ``U`` when omitted.

    Returns
    -------
    TermName
        ``div((nuEff*dev2(T(grad(field)))))``.
    """
    return TermName(f"div((nuEff*dev2(T(grad({field})))))")


def buoyancy_name() -> TermName:
    """Reconstructed buoyancy source in momentum."""
    return TermName("reconstruct((-ghf*snGrad(rhok))*magSf)")


# ---------------------------------------------------------------------------
# Term sets of whole equations
# ---------------------------------------------------------------------------
def convection_diffusion_terms(
    field: FieldName,
    diffusivity: FieldName,
    flux: FieldName = PHI,
) -> frozenset[TermName]:
    """Names of time-derivative, convection and diffusion terms.

    Parameters
    ----------
    field : FieldName
        Field the terms act on.
    diffusivity : FieldName
        Diffusivity in the Laplacian name.
    flux : FieldName, optional
        Convecting flux, ``phi`` when omitted.

    Returns
    -------
    frozenset of TermName
        ``ddt``, ``div`` and ``laplacian`` names for ``field``.
    """
    return frozenset(
        {
            ddt_name(field),
            div_name(field, flux),
            laplacian_name(field, diffusivity),
        }
    )


def radiation_term_names() -> frozenset[TermName]:
    """Diffusion, absorption and emission terms in the P1 equation."""
    return frozenset(
        {
            laplacian_name(INCIDENT_RADIATION, GAMMA_RAD),
            dissipation_name(INCIDENT_RADIATION),
            source_name(INCIDENT_RADIATION),
        }
    )
