"""Pressure boundary update, OpenFOAM ``constrainPressure``.

The function re-evaluates the pressure so a ``fixedFluxPressure`` patch
can form

``snGrad(p) = (phiHbyA - rho (Sf & U)) / (|Sf| rAtU)``.

Other patch types ignore the coupling fields.  There is no rotating
frame, so the flux is not made relative to an MRF.
"""

from __future__ import annotations

from gridfoam.boundary.conditions.interfaces import BoundaryInputs
from gridfoam.boundary.correct import (
    correct_coupled_boundary,
)
from gridfoam.core.fields import CellField, FaceField


def constrain_pressure(
    pressure: CellField,
    velocity: CellField,
    phi_hby_a: FaceField,
    r_at_u: CellField,
    *,
    rho: CellField | None = None,
) -> CellField:
    """Update pressure patches that read the predicted flux.

    Parameters
    ----------
    pressure : CellField
        Pressure unknown.
    velocity : CellField
        Velocity with a corrected boundary.  ``fixedFluxPressure`` reads
        ``Sf & U`` from it.
    phi_hby_a : FaceField
        Flux of the predicted velocity, OpenFOAM ``phiHbyA``.
    r_at_u : CellField
        Pressure diffusivity, ``rAU`` or SIMPLEC ``rAtU``, with a
        corrected boundary.
    rho : CellField, optional
        Density.  Omitted for kinematic pressure, where the factor is 1.

    Returns
    -------
    CellField
        Pressure with its boundary evaluated from the coupling fields.
    """
    return correct_coupled_boundary(
        pressure,
        BoundaryInputs(
            phi=phi_hby_a,
            phi_hby_a=phi_hby_a,
            velocity=velocity,
            r_at_u=r_at_u,
            rho=rho,
        ),
    )
