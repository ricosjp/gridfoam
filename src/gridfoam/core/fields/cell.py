"""Cell-centered fields with boundary conditions and time history."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from jaxtyping import Float
from phlower_tensor import PhlowerTensor, phlower_tensor
from torch import Tensor

from gridfoam.core.fields._history import store_old_time
from gridfoam.core.fields.boundary import (
    NO_CONDITIONS,
    BoundaryField,
    calculated_boundary,
    combine_boundary_psi,
    require_boundary,
)
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config.base import TensorValue
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.field_names import UNNAMED, FieldName
from gridfoam.utils.dimensions import PhlowerDimensionTensor, assert_compatible

if TYPE_CHECKING:
    from gridfoam.boundary.conditions.interfaces import BoundaryCondition


@dataclass(frozen=True)
class CellField:
    """Cell-centered tensor field with boundary conditions.

    Attributes
    ----------
    grid : IGrid
        Grid the field is defined on.
    data : torch.Tensor
        Cell values, ``[C, *s]``.
    dimension : PhlowerDimensionTensor
        OpenFOAM ``dimensionSet``.
    name : FieldName
        Label used for solver settings, logging and output.
    boundary : BoundaryField or None
        Patch conditions and any face values evaluated by
        ``correct_boundary``. Arithmetic produces a calculated boundary.
    old_time : CellField or None
        Field and boundary values from the previous time step.
        ``store_old_time`` limits the number of linked time levels.
    delta_t0 : float or None
        Step that produced the archived ``old_time`` values.  This is
        ``Time::deltaT0`` on the following step.
    calculated : bool
        Arithmetic result, like a ``calculated`` patch.  Stored boundary
        values are kept and are not recomputed by ``correct_boundary``.
    prev_iter : CellField or None
        Previous iteration within the current time step, saved by
        ``store_prev_iter`` for field relaxation.
    """

    grid: IGrid
    data: Float[Tensor, " C *s"]
    dimension: PhlowerDimensionTensor
    name: FieldName = UNNAMED
    boundary: BoundaryField | None = None
    old_time: CellField | None = None
    delta_t0: float | None = None
    calculated: bool = False
    prev_iter: CellField | None = None

    @property
    def _label(self) -> str:
        return self.name or "field"

    def __post_init__(self) -> None:
        if self.data.shape[0] != self.grid.num_cells:
            raise ValueError(
                f"{self._label}: expected {self.grid.num_cells} "
                + f"cells, got {tuple(self.data.shape)}"
            )

    # ------------------------------------------------------------------
    @classmethod
    def uniform(
        cls,
        grid: IGrid,
        value: TensorValue | Tensor | Sequence[int | float],
        dimension: PhlowerDimensionTensor,
        *,
        boundary_conditions: Mapping[
            PatchName, BoundaryCondition
        ] = NO_CONDITIONS,
        name: FieldName = UNNAMED,
    ) -> CellField:
        """Field holding ``value`` in every cell.

        Parameters
        ----------
        grid : IGrid
            Grid that owns the cells.
        value : tensor-like
            Uniform cell value.  A scalar fills a scalar field; a length-3
            sequence fills a vector field.
        dimension : PhlowerDimensionTensor
            OpenFOAM ``dimensionSet``.
        boundary_conditions : mapping, optional
            Patch conditions.  An empty mapping leaves ``boundary`` unset.
        name : FieldName, optional
            Field label.
        """
        v = torch.as_tensor(value, dtype=grid.dtype, device=grid.device)
        data = v.expand(grid.num_cells, *v.shape).clone()
        return cls(
            grid=grid,
            data=data,
            dimension=dimension,
            name=name,
            boundary=BoundaryField.create_conditions_only(
                grid, boundary_conditions
            ),
        )

    @classmethod
    def zeros(
        cls,
        grid: IGrid,
        dimension: PhlowerDimensionTensor,
        component_shape: tuple[int, ...] = (),
        *,
        boundary_conditions: Mapping[
            PatchName, BoundaryCondition
        ] = NO_CONDITIONS,
        name: FieldName = UNNAMED,
    ) -> CellField:
        """Zero field with the given component shape.

        Parameters
        ----------
        grid : IGrid
            Grid that owns the cells.
        dimension : PhlowerDimensionTensor
            OpenFOAM ``dimensionSet``.
        component_shape : tuple of int, optional
            Trailing axes of each cell value.  ``()`` is a scalar.
        boundary_conditions : mapping, optional
            Patch conditions.  An empty mapping leaves ``boundary`` unset.
        name : FieldName, optional
            Field label.
        """
        data = torch.zeros(
            (grid.num_cells, *component_shape),
            dtype=grid.dtype,
            device=grid.device,
        )
        return cls(
            grid=grid,
            data=data,
            dimension=dimension,
            name=name,
            boundary=BoundaryField.create_conditions_only(
                grid, boundary_conditions
            ),
        )

    # ------------------------------------------------------------------
    @property
    def component_shape(self) -> tuple[int, ...]:
        """Trailing axes of each cell value (empty for a scalar)."""
        return tuple(self.data.shape[1:])

    @property
    def is_scalar(self) -> bool:
        """Whether each cell holds a single scalar."""
        return self.component_shape == ()

    def with_data(self, data: Float[Tensor, " C *s"]) -> CellField:
        """Return a field with new cell values and the same patch conditions.

        The copy keeps ``old_time`` and ``prev_iter``. It clears ``calculated``
        and discards evaluated face values. Call ``correct_boundary`` when
        you need face values for the new data.

        Parameters
        ----------
        data : torch.Tensor
            Replacement values of shape ``[C, *s]`` in grid order.

        Returns
        -------
        CellField
            Field backed by ``data``. The original field is unchanged.

        Raises
        ------
        ValueError
            The number of rows in ``data`` differs from the cell count.

        Examples
        --------
        >>> from gridfoam.runner import Runner
        >>> path = "examples/optimize/lid_velocity/case.yaml"
        >>> u = Runner.from_config(path).prepare().fields["U"]
        >>> shifted = u.with_data(u.data + 1.0)
        >>> u.data[0].tolist(), shifted.data[0].tolist()
        ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        >>> shifted.boundary.values is None
        True
        """
        boundary = (
            None
            if self.boundary is None
            else replace(self.boundary, values=None)
        )
        return replace(self, data=data, boundary=boundary, calculated=False)

    def with_boundary_conditions(
        self, patches: Mapping[PatchName, BoundaryCondition]
    ) -> CellField:
        """Replace patch conditions and drop evaluated boundary values.

        Parameters
        ----------
        patches : Mapping[PatchName, BoundaryCondition]
            Replacement patch conditions; an empty mapping clears the boundary.

        Returns
        -------
        CellField
            Copy whose patch conditions replace the previous boundary.

        Raises
        ------
        ValueError
            ``patches`` does not name exactly the patches on the grid.
        """
        return replace(
            self,
            boundary=BoundaryField.create_conditions_only(self.grid, patches),
            calculated=False,
        )

    def with_name(self, name: FieldName) -> CellField:
        """Return a copy with a new field label.

        Parameters
        ----------
        name : FieldName
            Label used for solver settings, logging and output.

        Returns
        -------
        CellField
            Copy with the label ``name``.
        """
        return replace(self, name=name)

    def with_dimension(self, dimension: PhlowerDimensionTensor) -> CellField:
        """Relabel cells, boundaries and history without unit conversion.

        Parameters
        ----------
        dimension : PhlowerDimensionTensor
            Dimension set of the cells, boundaries, history, and ``prev_iter``.

        Returns
        -------
            CellField
                Copy relabeled with ``dimension`` and unchanged numeric values.
        """
        boundary = self.boundary
        if boundary is not None and boundary.values is not None:
            boundary = replace(
                boundary, values=boundary.values.with_dimension(dimension)
            )
        old = (
            None
            if self.old_time is None
            else self.old_time.with_dimension(dimension)
        )
        previous = (
            None
            if self.prev_iter is None
            else self.prev_iter.with_dimension(dimension)
        )
        return replace(
            self,
            dimension=dimension,
            boundary=boundary,
            old_time=old,
            prev_iter=previous,
        )

    def on_grid(self, grid: IGrid) -> CellField:
        """Re-associate the field with a grid of identical cell count.

            Old-time levels are moved onto ``grid`` as well.  ``prev_iter``
            is dropped because equation relaxation is restarted on the new
            geometry.

        Parameters
        ----------
            grid : IGrid
                Grid with the same number of cells as this field.

        Returns
        -------
            CellField
                Copy on ``grid`` with history moved and ``prev_iter`` dropped.

        Raises
        ------
        ValueError
            Cell count or stored patch names differ from ``grid``.
        """
        if grid.num_cells != self.grid.num_cells:
            raise ValueError("on_grid requires the same number of cells")
        boundary = (
            None
            if self.boundary is None
            else BoundaryField.create_conditions_only(
                grid, self.boundary.patches
            )
        )
        old = None if self.old_time is None else self.old_time.on_grid(grid)
        return replace(
            self,
            grid=grid,
            boundary=boundary,
            calculated=False,
            old_time=old,
            delta_t0=self.delta_t0,
            prev_iter=None,
        )

    def store_old_time(self, dt: float, *, levels: int = 1) -> CellField:
        """Archive this field as ``old_time``, OpenFOAM ``storeOldTime``.

        Call before overwriting the cell values.  ``dt`` becomes
        ``delta_t0`` on the returned field.  The snapshot keeps its
        boundary and drops ``prev_iter``.  Older levels are trimmed to
        ``levels - 1`` below the new snapshot.

        Parameters
        ----------
        dt : float
            Positive finite step that produced the values being archived.
        levels : int, optional
            Depth of the ``old_time`` chain to keep.  ``1`` is Euler,
            ``2`` is backward / Crank–Nicolson.  ``0`` clears the history.
        """
        return store_old_time(self, dt, levels, prev_iter=None)

    def store_prev_iter(self) -> CellField:
        """Copy the field for ``relax``, as ``storePrevIter``.

        The first call allocates the copy.  A later call overwrites it
        with the current cell values and boundary.  ``old_time`` is left
        out of the copy.
        """
        if self.prev_iter is None:
            snapshot = replace(self, prev_iter=None, old_time=None)
            return replace(self, prev_iter=snapshot)
        stored = replace(self.prev_iter, data=self.data, boundary=self.boundary)
        return replace(self, prev_iter=stored)

    def relax(self, alpha: float) -> CellField:
        """Blend with the stored iteration, as ``GeometricField::relax``.

        The blend is ``prev + alpha (psi - prev)``.  A patch whose
        condition is not ``assignable`` keeps its boundary value.
        ``alpha == 1`` returns this field.  Call
        ``store_prev_iter`` before the field is solved.

        Parameters
        ----------
        alpha : float
            Factor from ``relaxationFactors`` ``fields``.
        """
        if alpha == 1.0:
            return self
        previous = self.prev_iter
        if previous is None:
            raise ValueError(
                f"{self._label} has no previous iteration; call store_prev_iter"
            )
        data = previous.data + alpha * (self.data - previous.data)
        boundary = self._relaxed_boundary(previous, alpha)
        return replace(self, data=data, boundary=boundary)

    def _relaxed_boundary(
        self, previous: CellField, alpha: float
    ) -> BoundaryField | None:
        boundary = self.boundary
        if boundary is None or boundary.values is None:
            return boundary
        prev_boundary = previous.boundary
        if prev_boundary is None or prev_boundary.values is None:
            raise ValueError(
                f"{self._label} previous iteration has no boundary"
            )
        psi = boundary.values.psi
        prev_psi = prev_boundary.values.psi
        for name, patch_sides in self.grid.patches.items():
            if not boundary.patches[name].assignable:
                continue
            for patch_side in patch_sides:
                if patch_side.num_faces == 0:
                    continue
                current = psi.on_patch(patch_side)
                old = prev_psi.on_patch(patch_side)
                mixed = old + alpha * (current - old)
                psi = psi.scatter_boundary_side(
                    patch_side.kind, patch_side.side, patch_side.idx, mixed
                )
        values = replace(boundary.values, psi=psi)
        return replace(boundary, values=values)

    def detach(self) -> CellField:
        """Detach cell data, boundary, ``old_time`` and ``prev_iter``."""
        boundary = None if self.boundary is None else self.boundary.detach()
        old = None if self.old_time is None else self.old_time.detach()
        previous = None if self.prev_iter is None else self.prev_iter.detach()
        return replace(
            self,
            data=self.data.detach(),
            boundary=boundary,
            old_time=old,
            prev_iter=previous,
        )

    def to_phlower(self) -> PhlowerTensor:
        """Cell values as a ``PhlowerTensor`` carrying the dimension."""
        return phlower_tensor(self.data, dimension=self.dimension)

    def as_calculated(
        self,
        data: Float[Tensor, " C *s"],
        psi: FaceField,
        dimension: PhlowerDimensionTensor,
    ) -> CellField:
        """Build a derived field with a calculated boundary.

        Keeps ``grid`` / ``name`` from ``self``.  Drops old-time history
        and marks the result ``calculated=True``, matching OpenFOAM
        arithmetic and post-processed quantities such as ``rhok``.

        Parameters
        ----------
        data : torch.Tensor
            Cell values of the derived field, with shape ``[C, *s]``.
        psi : FaceField
            Boundary face values stored on the calculated field.
        dimension : PhlowerDimensionTensor
            Dimension set of the derived field.

        Returns
        -------
        CellField
            Derived field marked calculated, without old-time history.

        Raises
        ------
        ValueError
            ``data`` does not have one row for every cell.
        """
        assert_compatible(psi.dimension, dimension, "calculated boundary")
        return replace(
            self,
            data=data,
            boundary=BoundaryField(NO_CONDITIONS, calculated_boundary(psi)),
            dimension=dimension,
            calculated=True,
            old_time=None,
            prev_iter=None,
            delta_t0=None,
        )

    # -- arithmetic -------------------------------------------------------
    def __add__(self, other: CellField | Tensor | float) -> CellField:
        """Add a field or scalar and mark the result calculated."""
        return self._additive(other, torch.add)

    def __sub__(self, other: CellField | Tensor | float) -> CellField:
        """Subtract a field or scalar and mark the result calculated."""
        return self._additive(other, torch.sub)

    def __mul__(self, other: CellField | Tensor | float) -> CellField:
        """Multiply by a field or scalar and mark the result calculated."""
        if isinstance(other, CellField):
            dimension = self.dimension * other.dimension
            return self.as_calculated(
                self.data * other.data,
                combine_boundary_psi(self, other, torch.mul, dimension),
                dimension,
            )
        factor = _require_scalar_tensor(other)
        return self.as_calculated(
            self.data * factor,
            require_boundary(self).psi.map(lambda values: values * factor),
            self.dimension,
        )

    def __neg__(self) -> CellField:
        """Negate the field and mark the result calculated."""
        return self.as_calculated(
            -self.data,
            require_boundary(self).psi.map(torch.neg),
            self.dimension,
        )

    def _additive(
        self,
        other: CellField | Tensor | float,
        op: Callable[[Tensor, Tensor | float], Tensor],
    ) -> CellField:
        if not isinstance(other, CellField):
            shift = _require_scalar_tensor(other)
            return self.as_calculated(
                op(self.data, shift),
                require_boundary(self).psi.map(
                    lambda values: op(values, shift)
                ),
                self.dimension,
            )
        dimension = self.dimension + other.dimension
        return self.as_calculated(
            op(self.data, other.data),
            combine_boundary_psi(self, other, op, dimension),
            dimension,
        )


def _require_scalar_tensor(a: Float[Tensor, ""] | float) -> Float[Tensor, ""]:
    if isinstance(a, Tensor):
        if a.ndim != 0:
            raise ValueError("Expected a scalar tensor.")
        return a
    return torch.tensor(a)
