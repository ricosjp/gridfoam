"""``boundaryField`` conditions and their evaluated face data."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

import torch
from jaxtyping import Float, Int
from torch import Tensor

from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.utils.broadcast import broadcast_to
from gridfoam.utils.dimensions import PhlowerDimensionTensor, dimLength, dimless
from gridfoam.utils.safe import safe_positive_reciprocal

if TYPE_CHECKING:
    from gridfoam.boundary.conditions.interfaces import (
        BoundaryCondition,
        EvaluationKey,
        MixedHistory,
    )
    from gridfoam.core.fields.cell import CellField

NO_CONDITIONS: Mapping[PatchName, BoundaryCondition] = MappingProxyType({})
NO_HISTORY: Mapping[EvaluationKey, MixedHistory] = MappingProxyType({})


@dataclass(frozen=True)
class BoundaryEvaluation:
    """Evaluated boundary face data cached on a ``CellField``.

    Written by ``correct_boundary``.  Single-sided internal faces of the
    coefficient fields are zero.  Faces that still hold the adjacent
    cell value use a zero gradient, as OpenFOAM
    ``extrapolatedCalculated`` does.

    Attributes
    ----------
    psi : FaceField
        Boundary face value ``psi_b``.
    value_internal, value_boundary : FaceField
        Face value ``psi_f = value_internal * psi_O + value_boundary``.
        Dimensions are respectively ``1`` and ``[psi]``.
        OpenFOAM ``valueInternalCoeffs`` and ``valueBoundaryCoeffs``.
    gradient_internal, gradient_boundary : FaceField
        ``snGrad = gradient_internal * psi_O + gradient_boundary``.
        Dimensions are respectively ``1/length`` and ``[psi]/length``.
        OpenFOAM ``gradientInternalCoeffs`` and ``gradientBoundaryCoeffs``.
    fixed_cells : torch.Tensor
        Snapped immersed cells whose value is imposed on the cell,
        shape ``[K]``.
    fixed_values : torch.Tensor
        Values for ``fixed_cells``, shape ``[K, *s]``.
    implicit : bool
        Whether matrix assembly may read the coefficient fields.
        ``False`` for a ``calculated`` result: OpenFOAM refuses those
        coeffs.  Explicit ``snGrad`` still uses the gradient fields.
    fixed_faces : tuple
        Immersed patch side and local indices of its snapped Dirichlet faces.
        Several faces can share a fixed cell, even across opposite sides.
    """

    psi: FaceField
    value_internal: FaceField
    value_boundary: FaceField
    gradient_internal: FaceField
    gradient_boundary: FaceField
    fixed_cells: Int[Tensor, " K"]
    fixed_values: Float[Tensor, " K *s"]
    implicit: bool = True
    fixed_faces: tuple[tuple[PatchFaces, Tensor], ...] = ()

    def with_dimension(
        self, dimension: PhlowerDimensionTensor
    ) -> BoundaryEvaluation:
        """Relabel the unknown while retaining each coefficient's units.

        Parameters
        ----------
        dimension : PhlowerDimensionTensor
            Dimension set of the unknown.

        Returns
        -------
        BoundaryEvaluation
            Evaluation whose unknown is relabeled to ``dimension``.
        """
        return replace(
            self,
            psi=self.psi.with_dimension(dimension),
            value_internal=self.value_internal.with_dimension(dimless),
            value_boundary=self.value_boundary.with_dimension(dimension),
            gradient_internal=self.gradient_internal.with_dimension(
                dimless / dimLength
            ),
            gradient_boundary=self.gradient_boundary.with_dimension(
                dimension / dimLength
            ),
        )

    def detach(self) -> BoundaryEvaluation:
        """Detach every stored tensor from the autograd graph."""
        return replace(
            self,
            psi=self.psi.detach(),
            value_internal=self.value_internal.detach(),
            value_boundary=self.value_boundary.detach(),
            gradient_internal=self.gradient_internal.detach(),
            gradient_boundary=self.gradient_boundary.detach(),
            fixed_values=self.fixed_values.detach(),
        )


@dataclass(frozen=True)
class BoundaryField:
    """Boundary conditions and evaluated face data of a cell field.

    ``patches`` maps each patch name to its condition.
    ``values`` holds the evaluated face data from ``correct_boundary``
    or from arithmetic.  A calculated field uses an empty ``patches``
    map and keeps ``values`` (OpenFOAM ``GeometricField::boundaryField``).

    Attributes
    ----------
    patches : Mapping
        Boundary condition per patch name.
    values : BoundaryEvaluation or None
        Evaluated face values and linearization, or ``None`` until
        filled.
    history : Mapping
        Relaxed patch data retained when cell values change. Replacing
        the patch conditions or transferring to a new grid clears it.
    """

    patches: Mapping[PatchName, BoundaryCondition] = field(
        default=NO_CONDITIONS
    )
    values: BoundaryEvaluation | None = None
    history: Mapping[EvaluationKey, MixedHistory] = field(default=NO_HISTORY)

    @classmethod
    def create_conditions_only(
        cls, grid: IGrid, patches: Mapping[PatchName, BoundaryCondition]
    ) -> BoundaryField | None:
        """Store patch conditions, or return ``None`` for an empty mapping.

        Parameters
        ----------
        grid : IGrid
            Grid that owns the patches being stored.
        patches : Mapping[PatchName, BoundaryCondition]
            Boundary condition keyed by patch name.

        Returns
        -------
        BoundaryField or None
            Stored conditions, or ``None`` when ``patches`` is empty.

        Raises
        ------
        ValueError
            ``patches`` is not empty and its names differ from ``grid``.
        """
        if not patches:
            return None
        if patches.keys() != grid.patches.keys():
            missing = grid.patches.keys() - patches.keys()
            unknown = patches.keys() - grid.patches.keys()
            raise ValueError(
                f"boundary patches: missing {missing}, unknown {unknown}"
            )
        return BoundaryField(MappingProxyType(dict(patches)))

    def detach(self) -> BoundaryField:
        """Detach evaluated tensors; conditions are left unchanged."""
        if self.values is None and not self.history:
            return self
        history = self.history
        if history:
            history = MappingProxyType(
                {key: state.detach() for key, state in history.items()}
            )
        return replace(
            self,
            values=None if self.values is None else self.values.detach(),
            history=history,
        )


def require_boundary(field: CellField) -> BoundaryEvaluation:
    """Return evaluated face data directly, checking availability once.

    Parameters
    ----------
    field : CellField
        Cell field whose boundary has already been corrected.

    Returns
    -------
    BoundaryEvaluation
        Evaluated face data stored on ``field``.

    Raises
    ------
    ValueError
        ``field`` has no corrected boundary.
    """
    boundary = field.boundary
    if boundary is None or boundary.values is None:
        raise ValueError(
            (field.name or "field")
            + " has no corrected boundary; call correct_boundary first"
        )
    return boundary.values


def combine_boundary_psi(
    left: CellField,
    right: CellField,
    op: Callable[[Tensor, Tensor], Tensor],
    dimension: PhlowerDimensionTensor,
) -> FaceField:
    """Combine evaluated face values of two fields under ``op``.

    Parameters
    ----------
    left : CellField
        Cell field that supplies the left face values.
    right : CellField
        Cell field that supplies the right face values.
    op : Callable[[Tensor, Tensor], Tensor]
        Operation applied to each pair of stored face tensors.
    dimension : PhlowerDimensionTensor
        Dimension set written onto the combined face field.

    Returns
    -------
    FaceField
        Combined boundary face values, with history cleared.

    Raises
    ------
    ValueError
        Either field has no corrected boundary.
    """
    psi_l = require_boundary(left).psi
    psi_r = require_boundary(right).psi
    return replace(
        psi_l,
        single=op(psi_l.single, psi_r.single),
        domain=op(psi_l.domain, psi_r.domain),
        immersed_owner=op(psi_l.immersed_owner, psi_r.immersed_owner),
        immersed_neighbour=op(
            psi_l.immersed_neighbour, psi_r.immersed_neighbour
        ),
        dimension=dimension,
        old_time=None,
        delta_t0=None,
    )


def require_implicit_boundary(field: CellField) -> BoundaryEvaluation:
    """Return coefficients that an implicit operator may use.

    A ``calculated`` boundary still has a face value and an explicit
    ``snGrad``, but OpenFOAM refuses matrix coefficients for it.

    Parameters
    ----------
    field : CellField
        Cell field whose coefficients may enter a matrix.

    Returns
    -------
    BoundaryEvaluation
        Evaluated coefficients with ``implicit`` true.

    Raises
    ------
    ValueError
        The boundary has not been evaluated, or ``implicit`` is false.
    """
    values = require_boundary(field)
    if not values.implicit:
        raise ValueError(
            "cannot be called for a calculatedFvPatchField on"
            + f" {field.name or 'field'!r}. You are probably trying to"
            + " solve for a field with a default boundary condition."
        )
    return values


def calculated_boundary(psi: FaceField) -> BoundaryEvaluation:
    """Return the stored face value of a ``calculated`` patch.

    The face value does not depend on the owner cell.  Its normal gradient
    is ``(psi_b - psi_O) / |d|``, which is how OpenFOAM evaluates
    ``snGrad`` on a calculated patch.

    Parameters
    ----------
    psi : FaceField
        Face value stored for the calculated patch.

    Returns
    -------
    BoundaryEvaluation
        Evaluation of that face value with ``implicit`` false.
    """
    grid = psi.grid
    shape = psi.component_shape
    zeros = FaceField.zeros(grid, dimless, shape, name=psi.name)
    grad_i = zeros.with_dimension(dimless / dimLength)
    grad_b = zeros.with_dimension(psi.dimension / dimLength)
    for kind, side in grid.boundary_keys:
        inv = safe_positive_reciprocal(grid.boundary_distance(kind, side))
        values = psi.boundary_side(kind, side)
        weight = broadcast_to(inv, values)
        grad_i = grad_i.with_boundary_side(
            kind, side, -weight.expand_as(values)
        )
        grad_b = grad_b.with_boundary_side(kind, side, weight * values)
    empty = torch.empty(0, dtype=torch.long, device=grid.device)
    fixed_values = psi.single.new_zeros((0, *shape))
    return BoundaryEvaluation(
        psi, zeros, psi, grad_i, grad_b, empty, fixed_values, implicit=False
    )
