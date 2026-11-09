"""Pressure boundary update, OpenFOAM ``constrainPressure``.

The function re-evaluates the pressure so a ``fixedFluxPressure`` patch
can form

``snGrad(p) = (phiHbyA - rho (Sf & U)) / (|Sf| rAtU)``.

Other patch types ignore the coupling fields.  There is no rotating
frame, so the flux is not made relative to an MRF.
"""

from __future__ import annotations

from gridfoam.boundary.conditions.flow import (
    FixedFluxPressureBC,
    InletOutletBC,
    TotalPressureBC,
)
from gridfoam.boundary.correct import (
    correct_boundary,
    evaluate_local_boundaries,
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
    evaluations = evaluate_local_boundaries(pressure)
    # Patches that read the predicted flux are rebuilt from this corrector.
    # Every other type keeps the evaluation already stored above.
    if pressure.boundary is not None and not pressure.calculated:
        for name, condition in pressure.boundary.patches.items():
            for patch in pressure.grid.patches[name]:
                if not patch.num_faces:
                    continue
                if isinstance(condition, FixedFluxPressureBC):
                    evaluations[name, patch.kind, patch.side] = (
                        condition.evaluate(
                            pressure,
                            patch,
                            phi_hbya=phi_hby_a,
                            rAtU=r_at_u,
                            U=velocity,
                            rho=rho,
                        )
                    )
                elif isinstance(condition, TotalPressureBC):
                    evaluations[name, patch.kind, patch.side] = (
                        condition.evaluate(
                            pressure,
                            patch,
                            U=velocity,
                            phi=phi_hby_a,
                            rho=rho,
                        )
                    )
                elif isinstance(condition, InletOutletBC):
                    evaluations[name, patch.kind, patch.side] = (
                        condition.evaluate(
                            pressure,
                            patch,
                            phi=phi_hby_a,
                        )
                    )
    return correct_boundary(pressure, evaluations)
