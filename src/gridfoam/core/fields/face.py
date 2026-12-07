"""Face-centered fields on single-sided internal faces and boundary sides."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import assert_never

import torch
from jaxtyping import Float, Int
from phlower_tensor import PhlowerTensor, phlower_tensor
from torch import Tensor

from gridfoam.core.fields._history import store_old_time
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.enums import BoundaryKind, FaceSide
from gridfoam.meta.field_names import UNNAMED, FieldName
from gridfoam.utils.broadcast import broadcast_to
from gridfoam.utils.dimensions import (
    PhlowerDimensionTensor,
    dimArea,
)


@dataclass(frozen=True)
class FaceField:
    """Face-centered tensor field on single-sided faces and boundary sides.

    Attributes
    ----------
    grid : IGrid
        Grid that owns the face layout.
    single : torch.Tensor
        Values on single-sided internal faces, ``[Fs, *s]``.
    domain : torch.Tensor
        Values on the domain boundary side, ``[Fd, *s]``.
    immersed_owner, immersed_neighbour : torch.Tensor
        Owner and neighbour boundary sides of immersed faces, ``[Fi, *s]``.
    dimension : PhlowerDimensionTensor
        OpenFOAM ``dimensionSet``.
    name : FieldName
        Field label.
    old_time : FaceField or None
        OpenFOAM ``oldTime()`` of a surface field.  Older levels hang off
        this field; ``store_old_time`` trims them.
    delta_t0 : float or None
        Step that produced the archived ``old_time`` values.
    """

    grid: IGrid
    single: Float[Tensor, " Fs *s"]
    domain: Float[Tensor, " Fd *s"]
    immersed_owner: Float[Tensor, " Fi *s"]
    immersed_neighbour: Float[Tensor, " Fi *s"]
    dimension: PhlowerDimensionTensor
    name: FieldName = UNNAMED
    old_time: FaceField | None = None
    delta_t0: float | None = None

    # ------------------------------------------------------------------
    @classmethod
    def zeros(
        cls,
        grid: IGrid,
        dimension: PhlowerDimensionTensor,
        component_shape: tuple[int, ...] = (),
        *,
        name: FieldName = UNNAMED,
    ) -> FaceField:
        """Zero field on the single-sided faces and every boundary side.

        Parameters
        ----------
        grid : IGrid
            Grid that owns the face layout.
        dimension : PhlowerDimensionTensor
            OpenFOAM ``dimensionSet``.
        component_shape : tuple of int, optional
            Trailing axes of each face value.  ``()`` is a scalar.
        name : FieldName, optional
            Field label.
        """

        def zero(n: int) -> Tensor:
            return torch.zeros(
                (n, *component_shape), dtype=grid.dtype, device=grid.device
            )

        return cls(
            grid,
            zero(grid.internal.num_single_faces),
            zero(grid.boundary_side_size(BoundaryKind.DOMAIN)),
            zero(grid.boundary_side_size(BoundaryKind.IMMERSED)),
            zero(grid.boundary_side_size(BoundaryKind.IMMERSED)),
            dimension,
            name,
        )

    @classmethod
    def filled(
        cls,
        grid: IGrid,
        dimension: PhlowerDimensionTensor,
        value: float = 0.0,
        component_shape: tuple[int, ...] = (),
        *,
        name: FieldName = UNNAMED,
    ) -> FaceField:
        """Constant ``value`` on the single-sided faces and every boundary side.

        Parameters
        ----------
        grid : IGrid
            Grid that owns the face layout.
        dimension : PhlowerDimensionTensor
            OpenFOAM ``dimensionSet``.
        value : float, optional
            Fill value for every face.
        component_shape : tuple of int, optional
            Trailing axes of each face value.  ``()`` is a scalar.
        name : FieldName, optional
            Field label.
        """

        def full(n: int) -> Tensor:
            return torch.full(
                (n, *component_shape),
                value,
                dtype=grid.dtype,
                device=grid.device,
            )

        return cls(
            grid,
            full(grid.internal.num_single_faces),
            full(grid.boundary_side_size(BoundaryKind.DOMAIN)),
            full(grid.boundary_side_size(BoundaryKind.IMMERSED)),
            full(grid.boundary_side_size(BoundaryKind.IMMERSED)),
            dimension,
            name,
        )

    @classmethod
    def mag_Sf(
        cls,
        grid: IGrid,
        *,
        name: FieldName = UNNAMED,
    ) -> FaceField:
        """``|Sf|`` on the single-sided faces and every boundary side.

        Parameters
        ----------
        grid : IGrid
            Grid that owns the face layout.
        name : FieldName, optional
            Field label.

        Returns
        -------
        FaceField
            Area magnitudes on every stored face tensor.
        """
        domain = torch.linalg.vector_norm(
            grid.boundary_Sf(BoundaryKind.DOMAIN, FaceSide.OWNER), dim=1
        )
        owner = torch.linalg.vector_norm(
            grid.boundary_Sf(BoundaryKind.IMMERSED, FaceSide.OWNER), dim=1
        )
        neighbour = torch.linalg.vector_norm(
            grid.boundary_Sf(BoundaryKind.IMMERSED, FaceSide.NEIGHBOUR), dim=1
        )
        return cls(
            grid,
            grid.internal.mag_Sf_s,
            domain,
            owner,
            neighbour,
            dimArea,
            name,
        )

    @classmethod
    def from_packed(
        cls,
        grid: IGrid,
        packed: Float[Tensor, " Fpacked *s"],
        dimension: PhlowerDimensionTensor,
        *,
        name: FieldName = UNNAMED,
    ) -> FaceField:
        """Split a packed tensor into single-sided faces and boundary sides.

        Parameters
        ----------
        grid : IGrid
            Grid whose face counts define the split.
        packed : torch.Tensor
            Concatenation produced by ``pack``, rows
            ``Fs + Fd + Fi + Fi``.
        dimension : PhlowerDimensionTensor
            OpenFOAM ``dimensionSet``.
        name : FieldName, optional
            Field label.
        """
        sizes = (
            grid.internal.num_single_faces,
            grid.boundary_side_size(BoundaryKind.DOMAIN),
            grid.boundary_side_size(BoundaryKind.IMMERSED),
            grid.boundary_side_size(BoundaryKind.IMMERSED),
        )
        if packed.shape[0] != sum(sizes):
            raise ValueError(
                f"packed rows {packed.shape[0]} != {sum(sizes)} for {name}"
            )
        single, domain, owner, neighbour = torch.split(
            packed, list(sizes), dim=0
        )
        return cls(grid, single, domain, owner, neighbour, dimension, name)

    @classmethod
    def from_faces(
        cls,
        grid: IGrid,
        dimension: PhlowerDimensionTensor,
        *,
        single: Float[Tensor, " Fs *s"] | None = None,
        domain: Float[Tensor, " Fd *s"] | None = None,
        immersed_owner: Float[Tensor, " Fi *s"] | None = None,
        immersed_neighbour: Float[Tensor, " Fi *s"] | None = None,
        component_shape: tuple[int, ...] | None = None,
        name: FieldName = UNNAMED,
    ) -> FaceField:
        """Build a field from single-sided faces and boundary sides.

        Omitted tensors stay zero.

        Parameters
        ----------
        grid : IGrid
            Grid that owns the face layout.
        dimension : PhlowerDimensionTensor
            OpenFOAM ``dimensionSet``.
        single : torch.Tensor, optional
            Single-sided internal faces. Omitted values stay zero.
        domain : torch.Tensor, optional
            Domain boundary side. Omitted values stay zero.
        immersed_owner : torch.Tensor, optional
            Immersed owner side. Omitted values stay zero.
        immersed_neighbour : torch.Tensor, optional
            Immersed neighbour side. Omitted values stay zero.
        component_shape : tuple of int, optional
            Required when every tensor is omitted; otherwise taken from
            the first supplied tensor.
        name : FieldName, optional
            Field label.

        Returns
        -------
        FaceField
            Field on ``grid`` with the supplied sides.
        """
        given = [
            values
            for values in (single, domain, immersed_owner, immersed_neighbour)
            if values is not None
        ]
        if component_shape is None:
            if not given:
                raise ValueError(
                    "component_shape or one face tensor is required"
                )
            component_shape = tuple(given[0].shape[1:])
        base = cls.zeros(grid, dimension, component_shape, name=name)
        return replace(
            base,
            single=base.single if single is None else single,
            domain=base.domain if domain is None else domain,
            immersed_owner=(
                base.immersed_owner
                if immersed_owner is None
                else immersed_owner
            ),
            immersed_neighbour=(
                base.immersed_neighbour
                if immersed_neighbour is None
                else immersed_neighbour
            ),
        )

    # ------------------------------------------------------------------
    @property
    def component_shape(self) -> tuple[int, ...]:
        """Trailing axes of each face value (empty for a scalar)."""
        return tuple(self.single.shape[1:])

    def pack(self) -> Float[Tensor, " Fpacked *s"]:
        """Concatenate single-sided faces and boundary sides."""
        return torch.cat(
            (
                self.single,
                self.domain,
                self.immersed_owner,
                self.immersed_neighbour,
            ),
            dim=0,
        )

    def boundary_side(
        self, kind: BoundaryKind, side: FaceSide
    ) -> Float[Tensor, " Fb *s"]:
        """Return values on one boundary side.

        Parameters
        ----------
        kind : BoundaryKind
            Domain or immersed boundary.
        side : FaceSide
            Owner or neighbour side of that boundary.

        Returns
        -------
        torch.Tensor
            Stored values on that side, with shape ``[Fb, *s]``.
        """
        match kind:
            case BoundaryKind.DOMAIN:
                return self.domain
            case BoundaryKind.IMMERSED:
                match side:
                    case FaceSide.OWNER:
                        return self.immersed_owner
                    case FaceSide.NEIGHBOUR:
                        return self.immersed_neighbour
                    case _:
                        assert_never(side)
            case _:
                assert_never(kind)

    def on_patch(self, patch: PatchFaces) -> Float[Tensor, " Fp *s"]:
        """Return the values on one patch side.

        Parameters
        ----------
        patch : PatchFaces
            Patch side of this field's grid, from ``grid.patches``.

        Returns
        -------
        torch.Tensor
            One value per face of the patch side, ``[Fp, *s]``.
        """
        return self.boundary_side(patch.kind, patch.side)[patch.idx]

    def boundary_sides(self) -> tuple[Tensor, Tensor, Tensor]:
        """Domain, immersed owner, and immersed neighbour values."""
        return (self.domain, self.immersed_owner, self.immersed_neighbour)

    def with_boundary_side(
        self,
        kind: BoundaryKind,
        side: FaceSide,
        values: Float[Tensor, " Fb *s"],
    ) -> FaceField:
        """Return a copy with one boundary side replaced.

        Parameters
        ----------
        kind : BoundaryKind
            Domain or immersed boundary.
        side : FaceSide
            Owner or neighbour side of that boundary.
        values : torch.Tensor
            Values that replace that side, with shape ``[Fb, *s]``.

        Returns
        -------
        FaceField
            Copy with that boundary side set to ``values``.
        """
        match kind:
            case BoundaryKind.DOMAIN:
                return replace(self, domain=values)
            case BoundaryKind.IMMERSED:
                match side:
                    case FaceSide.OWNER:
                        return replace(self, immersed_owner=values)
                    case FaceSide.NEIGHBOUR:
                        return replace(self, immersed_neighbour=values)
                    case _:
                        assert_never(side)
            case _:
                assert_never(kind)

    def with_single(self, values: Float[Tensor, " Fs *s"]) -> FaceField:
        """Return a copy with the single-sided internal faces replaced.

        Parameters
        ----------
        values : torch.Tensor
            Values for ``single``, with shape ``[Fs, *s]``.

        Returns
        -------
        FaceField
            Copy with ``single`` set to ``values``.
        """
        return replace(self, single=values)

    def with_time_history(self, source: FaceField) -> FaceField:
        """Return a copy that carries the time history of ``source``.

        Arithmetic drops ``old_time``; a corrected flux that replaces
        ``source`` within a time step restores it with this method.

        Parameters
        ----------
        source : FaceField
            Field whose ``old_time`` and ``delta_t0`` are kept.

        Returns
        -------
        FaceField
            Copy with the history of ``source``.
        """
        return replace(self, old_time=source.old_time, delta_t0=source.delta_t0)

    def with_name(self, name: FieldName) -> FaceField:
        """Return a copy with a new field label.

        Parameters
        ----------
        name : FieldName
            Field label.

        Returns
        -------
        FaceField
            Copy with the label ``name``.
        """
        return replace(self, name=name)

    def with_dimension(self, dimension: PhlowerDimensionTensor) -> FaceField:
        """Relabel values and their time history; no unit conversion is made.

        Parameters
        ----------
        dimension : PhlowerDimensionTensor
            Dimension set written onto the values and their history.

        Returns
        -------
        FaceField
            Copy relabeled with ``dimension`` and unchanged values.
        """
        old = (
            None
            if self.old_time is None
            else self.old_time.with_dimension(dimension)
        )
        return replace(self, dimension=dimension, old_time=old)

    def scatter_boundary_side(
        self,
        kind: BoundaryKind,
        side: FaceSide,
        idx: Int[Tensor, " Fp"],
        values: Float[Tensor, " Fp *s"],
    ) -> FaceField:
        """Write ``values`` into selected faces of one boundary side.

        Parameters
        ----------
        kind : BoundaryKind
            Domain or immersed boundary.
        side : FaceSide
            Owner or neighbour side of that boundary.
        idx : torch.Tensor
            Indices of the faces that receive ``values``.
        values : torch.Tensor
            Values written at ``idx``, with shape ``[Fp, *s]``.

        Returns
        -------
        FaceField
            Copy with ``values`` written into the selected faces.
        """
        stored = self.boundary_side(kind, side)
        return self.with_boundary_side(
            kind, side, stored.index_put((idx,), values)
        )

    def map(self, fn: Callable[[Tensor], Tensor]) -> FaceField:
        """Apply ``fn`` to the single-sided faces and every boundary side.

        Parameters
        ----------
        fn : Callable[[Tensor], Tensor]
            Function applied to each stored face tensor.

        Returns
        -------
        FaceField
            Copy whose stored tensors are the results of ``fn``.
        """
        return replace(
            self,
            single=fn(self.single),
            domain=fn(self.domain),
            immersed_owner=fn(self.immersed_owner),
            immersed_neighbour=fn(self.immersed_neighbour),
        )

    def combine(
        self,
        other: FaceField,
        op: Callable[[Tensor, Tensor], Tensor],
        dimension: PhlowerDimensionTensor,
    ) -> FaceField:
        """Apply ``op`` to each pair of stored face tensors.

        Parameters
        ----------
        other : FaceField
            Field on the same faces.
        op : Callable[[Tensor, Tensor], Tensor]
            Function of this field's and ``other``'s stored tensors.
        dimension : PhlowerDimensionTensor
            Dimension of the result.

        Returns
        -------
        FaceField
            Combined field without time history.
        """
        return _binary(self, other, op, dimension)

    def detach(self) -> FaceField:
        """Detach stored face tensors and the ``old_time`` chain."""
        old = None if self.old_time is None else self.old_time.detach()
        return replace(self.map(torch.Tensor.detach), old_time=old)

    def store_old_time(self, dt: float, *, levels: int = 1) -> FaceField:
        """Archive this surface field as ``old_time``.

        ``dt`` becomes ``delta_t0`` on the returned field.  Older levels
        below the new snapshot are trimmed to ``levels - 1``.

        Parameters
        ----------
        dt : float
            Positive finite step that produced the values being archived.
        levels : int, optional
            Depth of the ``old_time`` chain to keep.  ``1`` is Euler,
            ``2`` is backward / Crank–Nicolson.  ``0`` clears the history.
        """
        return store_old_time(self, dt, levels)

    def to_phlower(self) -> PhlowerTensor:
        """Packed face values as a ``PhlowerTensor`` with the dimension."""
        return phlower_tensor(self.pack(), dimension=self.dimension)

    def on_grid(self, grid: IGrid) -> FaceField:
        """Re-associate with a grid sharing the same internal-face set.

        Single-sided values are kept on faces that stay non-immersed.
        Immersed boundary sides are reset to zero because the immersed
        face set may have changed (moving boundary). Old-time levels
        follow.

        Parameters
        ----------
        grid : IGrid
            Grid with the same number of internal faces.

        Returns
        -------
        FaceField
            Copy on ``grid`` with immersed sides reset and history moved.

        Raises
        ------
        ValueError
            ``grid`` does not have the same number of internal faces.
        """
        if grid.num_internal_faces != self.grid.num_internal_faces:
            raise ValueError("on_grid requires the same internal faces")
        full = torch.zeros(
            (grid.num_internal_faces, *self.component_shape),
            dtype=self.single.dtype,
            device=self.single.device,
        )
        full = full.index_put((self.grid.internal.single_idx,), self.single)
        n_immersed = grid.boundary_side_size(BoundaryKind.IMMERSED)
        zeros_im = torch.zeros(
            (n_immersed, *self.component_shape),
            dtype=self.single.dtype,
            device=self.single.device,
        )
        old = None if self.old_time is None else self.old_time.on_grid(grid)
        return replace(
            self,
            grid=grid,
            single=full[grid.internal.single_idx],
            immersed_owner=zeros_im,
            immersed_neighbour=zeros_im.clone(),
            old_time=old,
            delta_t0=self.delta_t0,
        )

    # -- arithmetic -------------------------------------------------------
    def __add__(self, other: FaceField) -> FaceField:
        """Add stored face tensors of the same shape."""
        return _binary(self, other, torch.add, self.dimension + other.dimension)

    def __sub__(self, other: FaceField) -> FaceField:
        """Subtract stored face tensors of the same shape."""
        return _binary(self, other, torch.sub, self.dimension + other.dimension)

    def __mul__(self, other: FaceField) -> FaceField:
        """Product of stored face tensors; a scalar broadcasts over vectors."""
        return _binary(
            self, other, _mul_face_values, self.dimension * other.dimension
        )

    def __neg__(self) -> FaceField:
        """Negate every stored face tensor."""
        return replace(self.map(torch.neg), old_time=None, delta_t0=None)

    def dot_Sf(self) -> FaceField:
        """Contract each stored face tensor with its area vector.

        The last axis has length 3.  Internal faces are positive along
        ``Sf`` from owner to neighbour.  Domain faces and the owner side
        of an immersed face use ``Sf``; the neighbour side uses ``-Sf``.
        The name is kept and the dimension is multiplied by area.

        Returns
        -------
        FaceField
            Contraction with the last axis removed.
        """
        grid = self.grid
        single = _dot_face_area(self.single, grid.internal.Sf_s)
        domain = _dot_face_area(
            self.domain,
            grid.boundary_Sf(BoundaryKind.DOMAIN, FaceSide.OWNER),
        )
        owner = _dot_face_area(
            self.immersed_owner,
            grid.boundary_Sf(BoundaryKind.IMMERSED, FaceSide.OWNER),
        )
        neighbour = _dot_face_area(
            self.immersed_neighbour,
            grid.boundary_Sf(BoundaryKind.IMMERSED, FaceSide.NEIGHBOUR),
        )
        return FaceField(
            grid,
            single,
            domain,
            owner,
            neighbour,
            self.dimension * dimArea,
            self.name,
        )

    def scale(self, factor: float | Tensor) -> FaceField:
        """Scale every stored face tensor and drop ``old_time``.

        Parameters
        ----------
        factor : float or Tensor
            Scalar, or a tensor that broadcasts over each stored face tensor.

        Returns
        -------
        FaceField
            Scaled field without time history.
        """
        scaled = self.map(lambda values: values * factor)
        return replace(scaled, old_time=None, delta_t0=None)


def _binary(
    a: FaceField,
    b: FaceField,
    op: Callable[[Tensor, Tensor], Tensor],
    dimension: PhlowerDimensionTensor,
) -> FaceField:
    """Apply ``op`` to each stored face tensor and drop time history."""
    return replace(
        a,
        single=op(a.single, b.single),
        domain=op(a.domain, b.domain),
        immersed_owner=op(a.immersed_owner, b.immersed_owner),
        immersed_neighbour=op(a.immersed_neighbour, b.immersed_neighbour),
        dimension=dimension,
        old_time=None,
        delta_t0=None,
    )


def _dot_face_area(
    values: Float[Tensor, " N *s 3"], area: Float[Tensor, " N 3"]
) -> Float[Tensor, " N *s"]:
    """Contract face vectors with area vectors on one stored face tensor."""
    return torch.einsum("n...j,nj->n...", values, area)


def _mul_face_values(left: Tensor, right: Tensor) -> Tensor:
    """Element-wise product with trailing-axis broadcast for scalars."""
    if left.dim() == right.dim():
        return left * right
    if left.dim() < right.dim():
        return broadcast_to(left, right) * right
    return left * broadcast_to(right, left)
