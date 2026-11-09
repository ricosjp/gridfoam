"""Turbulence fields carried between corrections and their time archive."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.ddt import old_time_levels

if TYPE_CHECKING:
    from gridfoam.algorithm.result import SolveRecord


@dataclass(frozen=True)
class TurbulenceState:
    """Turbulence fields between pressure-based corrections.

    Empty ``nu_eff`` is rebuilt on the next momentum call.
    ``wall_distance`` is OpenFOAM ``y`` for Spalart-Allmaras.
    """

    nu: CellField
    k: CellField | None = None
    epsilon: CellField | None = None
    nu_tilda: CellField | None = None
    wall_distance: Float[Tensor, " C"] | None = None
    nut: CellField | None = None
    nu_eff: CellField | None = None
    performances: tuple[SolveRecord, ...] = ()


def store_old_time(
    state: TurbulenceState, dt: float, scheme: IDiscretization
) -> TurbulenceState:
    """Archive transported fields before a time step.

    Depth follows each field's ``ddt(<field>)`` scheme.

    Parameters
    ----------
    state : TurbulenceState
        Turbulence state whose transported fields are archived.
    dt : float
        Time step stored as ``delta_t0`` on each archived field.
    scheme : IDiscretization
        Discretisation whose ``ddt`` scheme sets the archive depth.

    Returns
    -------
    TurbulenceState
        Copy with each present transported field archived.
    """

    def _one(field: CellField | None) -> CellField | None:
        if field is None:
            return None
        levels = old_time_levels(scheme.ddt_scheme(field.name).scheme)
        return field.store_old_time(dt, levels=levels)

    return replace(
        state,
        k=_one(state.k),
        epsilon=_one(state.epsilon),
        nu_tilda=_one(state.nu_tilda),
    )
