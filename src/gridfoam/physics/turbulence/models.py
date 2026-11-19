"""Setup metadata a turbulence closure declares.

Each closure class under :mod:`gridfoam.physics.turbulence.transport`
carries one :class:`TurbulenceModelInfo` as ``info``. It records what
the rest of the solver needs to know before any field exists: which
variables are transported, whether the closure reads the wall distance
or ``grad(U)``, and which term names its equations assemble.
:mod:`gridfoam.physics.turbulence.transport.registry` maps each
configuration class to its closure and answers these queries.

This module imports only the configuration layer, so a closure can
declare its metadata without pulling in the physics.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from phlower_tensor import PhlowerDimensionTensor

from gridfoam.meta.config.property import TurbulenceConfig
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import FieldName
from gridfoam.meta.term_names import TermName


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
    dimensions : mapping of FieldName to PhlowerDimensionTensor
        Dimension of each transported field, checked against the case.
    """

    transported: tuple[FieldName, ...] = ()
    needs_wall_distance: bool = False
    needs_gradient: bool = False
    terms: Mapping[EquationName, frozenset[TermName]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    dimensions: Mapping[FieldName, PhlowerDimensionTensor] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        if set(self.dimensions) != set(self.transported):
            raise ValueError(
                "dimensions must name exactly the transported fields"
            )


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
