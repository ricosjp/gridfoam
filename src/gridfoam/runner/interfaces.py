"""Case, mesh and snapshot-writer contracts used by output extensions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import fluxel

from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.config.base import Float3
from gridfoam.meta.field_names import FieldName
from gridfoam.runner.state import StepResult


@dataclass(frozen=True, kw_only=True)
class RemeshRequest:
    """Describe a candidate grid using absolute motion and refinement settings.

    A value of ``None`` keeps the corresponding setting from the last
    accepted grid. :meth:`Simulation.remesh` converts axis-angle input to a
    quaternion before constructing the request.

    Attributes
    ----------
    target_level : int or None
        Surface refinement level before uniform subdivision.
    refinement_regions : tuple or None
        Replacement boxes as ``(lower, upper, level)`` triples. An empty
        tuple clears all boxes.
    translation : tuple of float or None
        Displacement of the immersed surface from its original position.
    rotation_quaternion : tuple of float or None
        Absolute rotation as a unit quaternion ``[w, x, y, z]``.
    warn_outside_refinement : bool
        Warn if the surface intersects cells below ``target_level``.
    """

    target_level: int | None = None
    refinement_regions: tuple[tuple[Float3, Float3, int], ...] | None = None
    translation: Float3 | None = None
    rotation_quaternion: tuple[float, ...] | None = None
    warn_outside_refinement: bool = True


class IMeshBuilder(ABC):
    """Own the computational grid and rebuild it for moving bodies."""

    @property
    @abstractmethod
    def grid(self) -> IGrid:
        """Current computational grid."""

    @property
    @abstractmethod
    def grid_id(self) -> int:
        """Identity of the current mesh; advanced by each remesh."""

    @property
    @abstractmethod
    def fluxel_mesh(self) -> fluxel.CfdAxisProjectedMesh:
        """Fluxel mesh behind the current grid, written with snapshots."""

    @property
    @abstractmethod
    def is_dynamic(self) -> bool:
        """Whether :meth:`remeshed` may rebuild the grid."""

    @property
    @abstractmethod
    def mesh_path(self) -> str | None:
        """Immersed surface file, or ``None`` without a body."""

    @abstractmethod
    def remeshed(self, request: RemeshRequest) -> IMeshBuilder:
        """Prepare a new snapshot without modifying the published grid.

        Parameters
        ----------
        request : RemeshRequest
            Absolute settings to apply to the next grid.

        Returns
        -------
        IMeshBuilder
            A candidate with its own grid and incremented snapshot ID.

        Raises
        ------
        ValueError
            The mesh is not dynamic.
        """


class ICase(ABC):
    """Fields of one run and the solvers that advance them.

    Attributes
    ----------
    config : GridfoamConfig
        Validated case settings.
    mesh : IMeshBuilder
        Owner of the current grid.
    """

    config: GridfoamConfig
    mesh: IMeshBuilder

    @property
    @abstractmethod
    def fields(self) -> Mapping[FieldName, CellField]:
        """Current cell fields, read-only and replaced by each step."""

    @property
    @abstractmethod
    def fluxes(self) -> Mapping[FieldName, FaceField]:
        """Current face fluxes, read-only and replaced by each step."""

    @abstractmethod
    def step(
        self, index: int, time: float, dt: float, dt0: float
    ) -> StepResult:
        """Advance the fields by one time step or steady iteration.

        Parameters
        ----------
        index : int
            Index stored on the completed step.
        time : float
            Time stored on the completed step.
        dt : float
            Width of this step.
        dt0 : float
            Previous step width used to archive transient fields.

        Returns
        -------
        StepResult
            Fields, fluxes and solve records after this step.
        """

    @abstractmethod
    def remesh(
        self,
        target_level: int | None = None,
        refinement_regions: list[tuple[Float3, Float3, int]] | None = None,
        translation: Float3 | None = None,
        rotation_axis: fluxel.Axis | Float3 | None = None,
        rotation_angle: float | None = None,
        *,
        degrees: bool = False,
        rotation_quaternion: Sequence[float] | None = None,
        warn_outside_refinement: bool = True,
    ) -> IGrid:
        """Remesh and transfer every field for the next step.

        The case normalizes axis-angle inputs before calling the mesh builder.

        Returns
        -------
        IGrid
            Grid after remesh and field transfer.
        """


class ISnapshotWriter(ABC):
    """Write field snapshots of a run."""

    @abstractmethod
    def start(self, case: ICase) -> None:
        """Begin the output series before the first step.

        Parameters
        ----------
        case : ICase
            Case whose output settings and mesh are written.
        """

    @abstractmethod
    def write(self, case: ICase, state: StepResult) -> None:
        """Write one completed step.

        Parameters
        ----------
        case : ICase
            Case that produced ``state``.
        state : StepResult
            Completed step to write.
        """

    @abstractmethod
    def finish(self, case: ICase) -> None:
        """Close the series after the loop ends normally.

        Parameters
        ----------
        case : ICase
            Case whose output settings select the conversion.
        """
