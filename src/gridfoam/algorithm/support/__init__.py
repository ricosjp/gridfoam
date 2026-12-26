"""OpenFOAM-style utilities shared by coupling and potential flow.

Unlike :mod:`gridfoam.algorithm.coupling` (iteration stages), these
helpers are small reusable operations::

    constrain_hby_a    → predicted velocity boundary
    adjust_phi         → flux continuity before the Poisson solve
    constrain_pressure → pressure BC coefficients from HbyA
    solve_poisson      → non-orthogonal p / Φ equation
    wall_distance      → turbulence setup (y)
    courant_number / next_delta_t → transient time-step control
"""

from gridfoam.algorithm.support.courant import courant_number, next_delta_t
from gridfoam.algorithm.support.hby_a import constrain_hby_a
from gridfoam.algorithm.support.phi import adjust_phi
from gridfoam.algorithm.support.poisson import solve_poisson
from gridfoam.algorithm.support.pressure import constrain_pressure
from gridfoam.algorithm.support.regions import (
    PressureReference,
    PressureRegions,
)
from gridfoam.algorithm.support.wall_distance import wall_distance

__all__ = [
    "PressureReference",
    "PressureRegions",
    "adjust_phi",
    "constrain_hby_a",
    "constrain_pressure",
    "courant_number",
    "next_delta_t",
    "solve_poisson",
    "wall_distance",
]
