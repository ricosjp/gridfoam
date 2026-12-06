"""Reserved field labels.

``FieldName`` names an unknown, coefficient, or flux. It is a
:class:`typing.NewType` wrapper of ``str``: the type checker treats it
as distinct from a plain string, and the constructor returns that
string at runtime. The constants below are the labels the solver
itself uses. Labels that include another field name are built here too.
"""

from __future__ import annotations

from typing import NewType

FieldName = NewType("FieldName", str)

UNNAMED = FieldName("")

# Flow
PHI = FieldName("phi")
VELOCITY = FieldName("U")
PRESSURE = FieldName("p")
NU = FieldName("nu")
NU_EFF = FieldName("nuEff")
NU_MOLECULAR = FieldName("nuMolecular")
REYNOLDS_STRESS = FieldName("R")
RHOK = FieldName("rhok")
GH = FieldName("gh")
GHF = FieldName("ghf")
VISCOSITY = FieldName("viscosity")
# Local time-step reciprocal of the localEuler scheme.
R_DELTA_T = FieldName("rDeltaT")

# Heat and radiation
TEMPERATURE = FieldName("T")
ALPHA_T = FieldName("alphat")
ALPHA_EFF = FieldName("alphaEff")
INCIDENT_RADIATION = FieldName("G")
GAMMA_RAD = FieldName("gammaRad")
QR = FieldName("qr")

# Turbulence
NUT = FieldName("nut")
K = FieldName("k")
EPSILON = FieldName("epsilon")
OMEGA = FieldName("omega")
NU_TILDA = FieldName("nuTilda")
DK_EFF = FieldName("DkEff")
DEPSILON_EFF = FieldName("DepsilonEff")
DOMEGA_EFF = FieldName("DomegaEff")
DNU_TILDA_EFF = FieldName("DnuTildaEff")

# Pressure–velocity coupling and potential flow
HBY_A = FieldName("HbyA")
PHI_HBY_A = FieldName("phiHbyA")
RAU = FieldName("rAU")
RATU = FieldName("rAtU")
VELOCITY_POTENTIAL = FieldName("Phi")
P_RGH = FieldName("p_rgh")


def field_name(label: str) -> FieldName:
    """Case-file field label as a ``FieldName``.

    Parameters
    ----------
    label : str
        Case-file field label.

    Returns
    -------
    FieldName
        ``label`` wrapped as a ``FieldName``.
    """
    return FieldName(label)


def div_field_name(field: FieldName, flux: FieldName = PHI) -> FieldName:
    """Field label ``div(flux, field)`` for a divergence stored as a field.

    Parameters
    ----------
    field : FieldName
        Convected field.
    flux : FieldName, optional
        Convecting flux, ``phi`` when omitted.

    Returns
    -------
    FieldName
        The label ``div(flux, field)``.
    """
    return FieldName(f"div({flux}, {field})")


def viscous_stress_name(velocity: FieldName = VELOCITY) -> FieldName:
    """Scheme key of the explicit viscous stress tensor.

    Parameters
    ----------
    velocity : FieldName, optional
        Velocity field inside the scheme key, ``U`` when omitted.

    Returns
    -------
    FieldName
        Scheme key ``(nuEff*dev2(T(grad(velocity))))``.
    """
    return FieldName(f"(nuEff*dev2(T(grad({velocity}))))")


# Names owned by the incompressible-flow solver. A user equation must
# not replace one of these.
FLOW_UNKNOWNS = frozenset(
    {
        VELOCITY,
        PRESSURE,
        P_RGH,
        PHI,
        NU,
        NUT,
        NU_EFF,
        K,
        EPSILON,
        OMEGA,
        NU_TILDA,
        TEMPERATURE,
        ALPHA_T,
        INCIDENT_RADIATION,
    }
)
