"""Term names shared by equation assembly and operator weights.

``TermName`` is an assembled equation-term key. It is a
:class:`typing.NewType` wrapper of ``str``: the type checker treats it
as distinct from a plain string and from ``FieldName``, and the
constructor returns that string at runtime. An f-string is a plain
``str``. The builders below wrap it in ``TermName``. Field labels come
from :mod:`gridfoam.meta.field_names`.
"""

from __future__ import annotations

from typing import NewType

from gridfoam.meta.field_names import (
    ALPHA_EFF,
    GAMMA_RAD,
    INCIDENT_RADIATION,
    NU_EFF,
    PHI,
    TEMPERATURE,
    VELOCITY,
    FieldName,
)

TermName = NewType("TermName", str)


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


def reynolds_divergence_name() -> TermName:
    """Additional Reynolds-stress divergence in momentum."""
    return TermName("div(R)")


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


def momentum_term_names(
    field: FieldName = VELOCITY, *, reynolds: bool = False
) -> frozenset[TermName]:
    """Momentum terms, optionally including a bound Reynolds stress.

    Parameters
    ----------
    field : FieldName, optional
        Momentum unknown, ``U`` when omitted.
    reynolds : bool, optional
        Include the Reynolds-stress divergence ``div(R)``.

    Returns
    -------
    frozenset of TermName
        Convection, diffusion, stress divergence, and ``div(R)`` when
        ``reynolds`` is true.
    """
    names = convection_diffusion_terms(field, NU_EFF) | {
        stress_divergence_name(field)
    }
    if reynolds:
        names |= {reynolds_divergence_name()}
    return names


def temperature_term_names() -> frozenset[TermName]:
    """Temperature terms; the source is zero when radiation is inactive."""
    return convection_diffusion_terms(TEMPERATURE, ALPHA_EFF) | {
        source_name(TEMPERATURE)
    }


def radiation_term_names() -> frozenset[TermName]:
    """Diffusion, absorption and emission terms in the P1 equation."""
    return frozenset(
        {
            laplacian_name(INCIDENT_RADIATION, GAMMA_RAD),
            dissipation_name(INCIDENT_RADIATION),
            source_name(INCIDENT_RADIATION),
        }
    )
