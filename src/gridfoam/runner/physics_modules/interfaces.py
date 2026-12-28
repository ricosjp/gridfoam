"""Interface every physics module implements, and its field requirement.

``IPhysicsModule.initialize`` reads a
:class:`~gridfoam.runner.state.SimulationState` and returns a new one, as every
stage of a step does; :class:`ModuleSetup` carries the grid, schemes and
solvers it may need.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from phlower_tensor import PhlowerDimensionTensor

from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.runner.state import SimulationState

if TYPE_CHECKING:
    from gridfoam.algorithm.coupling.interfaces import (
        IBodyForce,
        ICoupledStage,
    )
    from gridfoam.equation.context import SolverContext
    from gridfoam.meta.field_names import FieldName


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
    memory : bool
        The field keeps a Crank-Nicolson history. Histories are allocated
        in the insertion order of :meth:`IPhysicsModule.fields`.
    reported : bool
        ``solverInfo`` reports this field's residuals by default, in the
        insertion order of :meth:`IPhysicsModule.fields`.
    """

    dimension: PhlowerDimensionTensor | None = None
    shape: tuple[int, ...] | None = None
    solved: bool = False
    transient: bool = False
    memory: bool = False
    reported: bool = False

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

        Raises
        ------
        ValueError
            Both requirements set a ``dimension`` or a ``shape`` and the
            two differ, so no field satisfies both.
        """
        self._check_compatible(other)
        return FieldRequirement(
            self.dimension if other.dimension is None else other.dimension,
            self.shape if other.shape is None else other.shape,
            self.solved or other.solved,
            self.transient or other.transient,
            self.memory or other.memory,
            self.reported or other.reported,
        )

    def _check_compatible(self, other: FieldRequirement) -> None:
        if (
            self.dimension is not None
            and other.dimension is not None
            and not self.dimension == other.dimension
        ):
            raise ValueError(
                "conflicting dimension requirements: "
                f"{self.dimension.to_dict()} and {other.dimension.to_dict()}"
            )
        if (
            self.shape is not None
            and other.shape is not None
            and self.shape != other.shape
        ):
            raise ValueError(
                f"conflicting shape requirements: {self.shape} and "
                f"{other.shape}"
            )


@dataclass(frozen=True)
class ModuleSetup:
    """Case-wide inputs a physics module reads while initializing.

    Attributes
    ----------
    grid : IGrid
        Current computational grid.
    scheme : IDiscretization
        ``fvSchemes`` lookup.
    solution : ISolverProvider
        Linear solvers and relaxation factors.
    """

    grid: IGrid
    scheme: IDiscretization
    solution: ISolverProvider


@dataclass(frozen=True)
class ModuleContributions:
    """Stages and body forces a module adds to the flow algorithm.

    Attributes
    ----------
    stages : tuple of ICoupledStage
        Solved between the momentum predictor and the pressure equation,
        in solve order.
    forces : tuple of IBodyForce
        Added in the predictor and the pressure corrector. Forces from
        every module add up.
    """

    stages: tuple[ICoupledStage, ...] = ()
    forces: tuple[IBodyForce, ...] = ()


class IPhysicsModule(ABC):
    """One physical model of a case and its demands on the runner.

    Every method is abstract: a module states each demand, returning an
    empty value when it has none, so a forgotten one fails at
    instantiation instead of silently doing nothing. Each
    :class:`FieldRequirement` says whether its field is solved, transient,
    stored as history or reported. Stages and body forces travel together
    as one :class:`ModuleContributions`.
    """

    @abstractmethod
    def fields(self) -> Mapping[FieldName, FieldRequirement]:
        """Fields the module reads or solves, with their requirements.

        Returns
        -------
        mapping of FieldName to FieldRequirement
            Checked once when the case is validated. ``memory`` and
            ``reported`` select histories and default residual reports,
            in insertion order.
        """

    @abstractmethod
    def initialize(
        self, state: SimulationState, setup: ModuleSetup
    ) -> SimulationState:
        """Prepare the module's fields once the flow is initialized.

        Parameters
        ----------
        state : SimulationState
            State with velocity, pressure, ``phi`` and ``nu`` in place.
            Earlier modules have already run.
        setup : ModuleSetup
            Grid, schemes and solvers of the case.

        Returns
        -------
        SimulationState
            ``state`` with the module's fields, fluxes and model state.
        """

    @abstractmethod
    def contributions(self, context: SolverContext) -> ModuleContributions:
        """Stages and body forces added when the flow algorithm is built.

        Parameters
        ----------
        context : SolverContext
            Discretization, solvers and term weights of the case.

        Returns
        -------
        ModuleContributions
            Stages in solve order and body forces that add up across
            modules. Empty when the module adds neither.
        """
