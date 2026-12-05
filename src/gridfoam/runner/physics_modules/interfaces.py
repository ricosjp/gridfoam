"""Interface every physics module implements, and its field requirement.

``IModuleCase`` is the part of a case that ``IPhysicsModule.initialise``
reads and updates. It is a protocol, so the runner's ``Simulation``
satisfies it without this module depending on the runner.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from phlower_tensor import PhlowerDimensionTensor

if TYPE_CHECKING:
    from gridfoam.algorithm.coupling.interfaces import ICoupledStage
    from gridfoam.core.fields import CellField, FaceField
    from gridfoam.equation.context import SolverContext
    from gridfoam.fv.discretization import FvDiscretization
    from gridfoam.linalg.solver_provider import SolverProvider
    from gridfoam.meta.enums import EquationName
    from gridfoam.meta.field_names import FieldName
    from gridfoam.physics.turbulence.state import TurbulenceState
    from gridfoam.runner.interfaces import IMeshBuilder


@dataclass(frozen=True)
class FieldRequirement:
    """What a module needs of one field in ``conditions``.

    Attributes
    ----------
    dimension : PhlowerDimensionTensor or None
        Dimension the field must have when the case defines it.
    shape : tuple of int or None
        Component shape of a field the case must define; ``None`` leaves
        the field optional.
    solved : bool
        ``fvSolution`` must name a solver for the field.
    transient : bool
        The field has a time derivative, so ``localEuler`` needs
        ``rDeltaT``.
    """

    dimension: PhlowerDimensionTensor | None = None
    shape: tuple[int, ...] | None = None
    solved: bool = False
    transient: bool = False

    def __or__(self, other: FieldRequirement) -> FieldRequirement:
        """Return the requirement satisfying both ``self`` and ``other``.

        Parameters
        ----------
        other : FieldRequirement
            Second requirement on the same field.

        Returns
        -------
        FieldRequirement
            Each check that either requirement asks for.
        """
        return FieldRequirement(
            self.dimension if other.dimension is None else other.dimension,
            self.shape if other.shape is None else other.shape,
            self.solved or other.solved,
            self.transient or other.transient,
        )


@runtime_checkable
class IModuleCase(Protocol):
    """Case state a physics module prepares in ``initialise``.

    Attributes
    ----------
    mesh : IMeshBuilder
        Owner of the current grid.
    fields : dict of FieldName to CellField
        Current cell fields; a module adds or replaces its own.
    fluxes : dict of FieldName to FaceField
        Current face fluxes; a module adds or replaces its own.
    scheme : FvDiscretization
        ``fvSchemes`` lookup.
    solution : SolverProvider
        Linear solvers and relaxation factors.
    turbulence_state : TurbulenceState or None
        Molecular viscosity and transported turbulence fields; the
        turbulence module sets it.
    """

    mesh: IMeshBuilder
    fields: dict[FieldName, CellField]
    fluxes: dict[FieldName, FaceField]
    scheme: FvDiscretization
    solution: SolverProvider
    turbulence_state: TurbulenceState | None

    def sync_models(self) -> None:
        """Expose updated model fields for user equations and output."""
        ...


class IPhysicsModule(ABC):
    """One physical model of a case and its demands on the runner.

    Every method is abstract: a module states each demand, returning an
    empty value when it has none, so a forgotten one fails at
    instantiation instead of silently doing nothing.
    """

    @abstractmethod
    def fields(self) -> Mapping[FieldName, FieldRequirement]:
        """Fields the module reads or solves, with their requirements.

        Returns
        -------
        mapping of FieldName to FieldRequirement
            Checked once when the case is validated.
        """

    @abstractmethod
    def memory_equations(self) -> tuple[EquationName, ...]:
        """Equations that keep a Crank-Nicolson history across steps.

        Returns
        -------
        tuple of EquationName
            Histories the case allocates.
        """

    @abstractmethod
    def reported_fields(self) -> tuple[FieldName, ...]:
        """Fields whose residuals ``solverInfo`` reports by default.

        Returns
        -------
        tuple of FieldName
            Fields in report order.
        """

    @abstractmethod
    def initialise(self, case: IModuleCase) -> None:
        """Prepare the module's fields once the flow is initialised.

        Parameters
        ----------
        case : IModuleCase
            Case with velocity, pressure, ``phi`` and ``nu`` in place.
            Earlier modules have already run.
        """

    @abstractmethod
    def coupled_stages(
        self, context: SolverContext
    ) -> tuple[ICoupledStage, ...]:
        """Stages solved between the momentum predictor and pressure.

        Parameters
        ----------
        context : SolverContext
            Discretisation, solvers, weights and histories of the case.

        Returns
        -------
        tuple of ICoupledStage
            Stages in solve order.
        """
