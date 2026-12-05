"""Turbulence fields carried between corrections and their time archive."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.ddt import old_time_levels
from gridfoam.meta.field_names import FieldName

if TYPE_CHECKING:
    from gridfoam.linalg.performance import SolveRecord


@dataclass(frozen=True)
class TurbulenceState:
    """Turbulence fields between pressure-based corrections.

    Empty ``nu_eff`` is rebuilt on the next momentum call.
    ``wall_distance`` is OpenFOAM ``y`` for models that read it.

    Attributes
    ----------
    nu : CellField
        Molecular kinematic viscosity.
    transported : mapping of FieldName to CellField
        Fields the model solves, keyed by their OpenFOAM name (``k``,
        ``epsilon``, ``nuTilda`` ...). Empty for algebraic closures.
    wall_distance : Tensor or None
        Distance of each cell centre to the nearest wall.
    nut : CellField or None
        Turbulent viscosity with its patch conditions.
    nu_eff : CellField or None
        ``nu + nut`` used by the momentum equation.
    performances : tuple of SolveRecord
        Linear solves of the last correction.
    """

    nu: CellField
    transported: Mapping[FieldName, CellField] = field(
        default_factory=lambda: MappingProxyType({})
    )
    wall_distance: Float[Tensor, " C"] | None = None
    nut: CellField | None = None
    nu_eff: CellField | None = None
    performances: tuple[SolveRecord, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "transported", MappingProxyType(dict(self.transported))
        )

    def get(self, name: FieldName) -> CellField | None:
        """Transported field ``name``, or ``None`` when it is absent.

        Parameters
        ----------
        name : FieldName
            OpenFOAM name of the transported field.

        Returns
        -------
        CellField or None
            The stored field.
        """
        return self.transported.get(name)

    def with_transported(
        self, fields: Mapping[FieldName, CellField]
    ) -> TurbulenceState:
        """Copy with ``fields`` replacing or adding transported fields.

        Parameters
        ----------
        fields : mapping of FieldName to CellField
            Updated fields; names not listed keep their stored value.

        Returns
        -------
        TurbulenceState
            New state; ``nut`` and ``nu_eff`` are kept unchanged.
        """
        return replace(self, transported={**self.transported, **fields})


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
        Copy with each transported field archived.
    """
    archived = {
        name: value.store_old_time(
            dt, levels=old_time_levels(scheme.ddt_scheme(value.name).scheme)
        )
        for name, value in state.transported.items()
    }
    return state.with_transported(archived)
