"""Extension point of the two-equation RAS closures.

:class:`~gridfoam.physics.turbulence.ras.two_equation.TwoEquationTransport`
runs the shared sequence; an :class:`ISecondEquation` supplies the second
field, both diffusivities and both source sets. The k-epsilon closures
differ only in their :class:`IEpsilonSourceModel`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import FieldName
from gridfoam.physics.turbulence.interfaces import ISourceTerms
from gridfoam.physics.turbulence.state import TurbulenceState


@dataclass(frozen=True)
class TwoEquationInputs:
    """Fields fixed before the second-field solve.

    Attributes
    ----------
    state : TurbulenceState
        State before the correction, for the molecular viscosity and
        the wall distance.
    gradient : Tensor
        Velocity gradient, shape ``(C, 3, 3)``.
    divergence : Tensor
        Cell velocity divergence from the flux.
    k : CellField
        Bounded turbulent kinetic energy.
    second : CellField
        Bounded second field with evaluated wall cells.
    nut : CellField
        Lagged eddy viscosity.
    generation : Tensor
        Production with the wall-function cells replaced.
    """

    state: TurbulenceState
    gradient: Float[Tensor, "C 3 3"]
    divergence: Float[Tensor, " C"]
    k: CellField
    second: CellField
    nut: CellField
    generation: Float[Tensor, " C"]


@dataclass(frozen=True)
class TwoEquationTerms:
    """Diffusivities and sources one closure adds to the sequence.

    Attributes
    ----------
    second_diffusivity : Tensor
        Turbulent part of the second field's diffusivity; the molecular
        viscosity is added by the sequence.
    k_diffusivity : Tensor
        Turbulent part of the ``k`` diffusivity.
    second_sources : ISourceTerms
        Sources of the second field.
    """

    second_diffusivity: Float[Tensor, " C"]
    k_diffusivity: Float[Tensor, " C"]
    second_sources: ISourceTerms


class ISecondEquation(ABC):
    """The closure-specific part of a two-equation RAS model."""

    @property
    @abstractmethod
    def field(self) -> FieldName:
        """Name of the second transported field."""
        ...

    @property
    @abstractmethod
    def equation(self) -> EquationName:
        """Identity of the second equation, for weights and history."""
        ...

    @property
    @abstractmethod
    def diffusivity(self) -> FieldName:
        """Name of the second field's effective diffusivity."""
        ...

    @property
    @abstractmethod
    def floor(self) -> float:
        """Lower bound of the second field."""
        ...

    @property
    @abstractmethod
    def k_floor(self) -> float:
        """Lower bound of ``k``."""
        ...

    @abstractmethod
    def terms(self, inputs: TwoEquationInputs) -> TwoEquationTerms:
        """Diffusivities and sources from the fields fixed before the solve.

        Parameters
        ----------
        inputs : TwoEquationInputs
            Bounded fields, lagged ``nut`` and the production.

        Returns
        -------
        TwoEquationTerms
            Turbulent diffusivities and the second field's sources.
        """
        ...

    @abstractmethod
    def k_sources(
        self, inputs: TwoEquationInputs, solved: CellField
    ) -> ISourceTerms:
        """Build the ``k`` sources once the second field has been solved.

        Parameters
        ----------
        inputs : TwoEquationInputs
            The fields fixed before the solves, including the production.
        solved : CellField
            Second field just solved; its dissipation enters ``k``.

        Returns
        -------
        ISourceTerms
            Production, dilatation and dissipation of ``k``.
        """
        ...


@dataclass(frozen=True)
class EpsilonSourceInputs:
    """Fields an epsilon source reads, fixed before the epsilon solve.

    Attributes
    ----------
    gradient : Tensor
        ``grad(U)`` of shape ``(cells, 3, 3)``.
    divergence : Tensor
        ``div(phi)`` per cell.
    k : CellField
        Bounded turbulent kinetic energy.
    generation : Tensor
        Production ``G`` of the k equation, wall cells included.
    nu : Tensor
        Molecular viscosity per cell.
    """

    gradient: Float[Tensor, " C 3 3"]
    divergence: Float[Tensor, " C"]
    k: CellField
    generation: Float[Tensor, " C"]
    nu: Float[Tensor, " C"]


class IEpsilonSourceModel(ABC):
    """Epsilon sources of one k-epsilon closure."""

    @abstractmethod
    def sources(self, inputs: EpsilonSourceInputs) -> ISourceTerms:
        """Build the epsilon sources from the fields of this iteration.

        Parameters
        ----------
        inputs : EpsilonSourceInputs
            Fields fixed before the epsilon solve.

        Returns
        -------
        ISourceTerms
            Source matrices of the epsilon equation.
        """
