from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import BoundaryKind, FaceSide
from gridfoam.utils.safe import safe_unit_vector


@dataclass(frozen=True)
class PatchFaces:
    """Geometry of one patch side.

    A patch side is one named patch restricted to one boundary side.
    ``mask`` selects those faces inside the parent boundary side.

    Attributes
    ----------
    name : PatchName
        Patch the faces belong to.
    kind : BoundaryKind
        Domain box or immersed surface.
    side : FaceSide
        Adjacent cell this patch side belongs to. Domain patch sides
        are ``OWNER``.
    mask : torch.Tensor
        Boolean selection inside the parent boundary side, ``[Fb]``.
    idx : torch.Tensor
        Integer indices of the selected faces inside that boundary side.
    adj_cells : torch.Tensor
        Adjacent cell of each selected face, ``[Fp]``.
    d_vec : torch.Tensor
        Cell center to boundary point, ``[Fp, 3]``.
    mag_d : torch.Tensor
        Distance from the cell center to the boundary point, ``[Fp]``.
    Sf : torch.Tensor
        Outward area vector, ``[Fp, 3]``.
    mag_Sf : torch.Tensor
        Face area given by the norm of ``Sf``, ``[Fp]``.
    near_boundary : torch.Tensor
        Immersed faces whose cell center lies (numerically) on the boundary;
        their Dirichlet value is imposed on the cell (Gibou snapping).
        All ``False`` for domain faces.
    anchor_id : torch.Tensor
        Surface-mesh face anchoring each immersed face, ``[Fp]``;
        ``-1`` for domain faces.
    wall_normal : torch.Tensor
        Unit normal, ``[Fp, 3]``. Domain faces use the direction of ``Sf``.
        Immersed faces use the surface mesh normal, which may be oblique
        to the grid face.
    half_width : torch.Tensor
        Distance along the face axis from the adjacent cell center to
        that cell's own face plane, ``[Fp]``.
    """

    name: PatchName
    kind: BoundaryKind
    side: FaceSide
    mask: Bool[Tensor, " Fb"]
    idx: Int[Tensor, " Fp"]
    adj_cells: Int[Tensor, " Fp"]
    d_vec: Float[Tensor, " Fp 3"]
    mag_d: Float[Tensor, " Fp"]
    Sf: Float[Tensor, " Fp 3"]
    mag_Sf: Float[Tensor, " Fp"]
    near_boundary: Bool[Tensor, " Fp"]
    anchor_id: Int[Tensor, " Fp"]
    wall_normal: Float[Tensor, " Fp 3"]
    half_width: Float[Tensor, " Fp"]

    def face_centers(
        self, cell_centers: Float[Tensor, " C 3"]
    ) -> Float[Tensor, " Fp 3"]:
        """Return the boundary point of each face.

        Parameters
        ----------
        cell_centers : Tensor
            Cell centers of the grid the patch belongs to.

        Returns
        -------
        Tensor
            Adjacent cell center plus ``d_vec``: the face center of a
            domain face, the surface point of an immersed one.
        """
        return cell_centers[self.adj_cells] + self.d_vec

    @classmethod
    def from_domain_patch(
        cls,
        name: PatchName,
        mask: Bool[Tensor, " Fb"],
        adj_cells: Int[Tensor, " Fp"],
        d_vec: Float[Tensor, " Fp 3"],
        Sf: Float[Tensor, " Fp 3"],
    ) -> PatchFaces:
        idx = torch.nonzero(mask, as_tuple=True)[0]
        mag_d = torch.linalg.vector_norm(d_vec, dim=-1)
        mag_Sf = torch.linalg.vector_norm(Sf, dim=-1)
        near_boundary = torch.zeros_like(adj_cells, dtype=torch.bool)
        anchor_id = torch.full_like(adj_cells, -1)
        wall_normal = safe_unit_vector(Sf)
        return cls(
            name=name,
            kind=BoundaryKind.DOMAIN,
            side=FaceSide.OWNER,
            mask=mask,
            idx=idx,
            adj_cells=adj_cells,
            d_vec=d_vec,
            mag_d=mag_d,
            Sf=Sf,
            mag_Sf=mag_Sf,
            near_boundary=near_boundary,
            anchor_id=anchor_id,
            wall_normal=wall_normal,
            half_width=mag_d,
        )

    @classmethod
    def from_axis_projected_patch(
        cls,
        name: PatchName,
        side: FaceSide,
        mask: Bool[Tensor, " Fb"],
        adj_cells: Int[Tensor, " Fp"],
        d_vec: Float[Tensor, " Fp 3"],
        Sf: Float[Tensor, " Fp 3"],
        near_boundary: Bool[Tensor, " Fp"],
        anchor_id: Int[Tensor, " Fp"],
        wall_normal: Float[Tensor, " Fp 3"],
        half_width: Float[Tensor, " Fp"],
    ) -> PatchFaces:
        idx = torch.nonzero(mask, as_tuple=True)[0]
        mag_d = torch.linalg.vector_norm(d_vec, dim=-1)
        mag_Sf = torch.linalg.vector_norm(Sf, dim=-1)
        return cls(
            name=name,
            kind=BoundaryKind.IMMERSED,
            side=side,
            mask=mask,
            idx=idx,
            adj_cells=adj_cells,
            d_vec=d_vec,
            mag_d=mag_d,
            Sf=Sf,
            mag_Sf=mag_Sf,
            near_boundary=near_boundary,
            anchor_id=anchor_id,
            wall_normal=wall_normal,
            half_width=half_width,
        )

    @property
    def num_faces(self) -> int:
        """Number of faces."""
        return self.adj_cells.shape[0]

    @property
    def axis_cosine(self) -> Float[Tensor, " Fp"]:
        """``|n . e_axis|`` between the wall normal and the face axis."""
        return (safe_unit_vector(self.Sf) * self.wall_normal).sum(dim=-1).abs()

    @property
    def wall_law_distance(self) -> Float[Tensor, " Fp"]:
        """Wall-normal distance ``|d . n|`` of the adjacent cell center.

        It equals ``axis_cosine * mag_d`` and may be zero.
        """
        return (self.d_vec * self.wall_normal).sum(dim=-1).abs()

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> PatchFaces:
        """Return this patch side on ``device``.

        The original patch side is unchanged.

        Parameters
        ----------
        device : torch.device or str
            Target device. Aliases such as "cuda" are resolved.
        non_blocking : bool, optional
            Allow an asynchronous copy when the tensors support it.

        Returns
        -------
        PatchFaces
            Patch side whose tensors live on ``device``.
        """
        return PatchFaces(
            name=self.name,
            kind=self.kind,
            side=self.side,
            mask=self.mask.to(device, non_blocking=non_blocking),
            idx=self.idx.to(device, non_blocking=non_blocking),
            adj_cells=self.adj_cells.to(device, non_blocking=non_blocking),
            d_vec=self.d_vec.to(device, non_blocking=non_blocking),
            mag_d=self.mag_d.to(device, non_blocking=non_blocking),
            Sf=self.Sf.to(device, non_blocking=non_blocking),
            mag_Sf=self.mag_Sf.to(device, non_blocking=non_blocking),
            near_boundary=self.near_boundary.to(
                device, non_blocking=non_blocking
            ),
            anchor_id=self.anchor_id.to(device, non_blocking=non_blocking),
            wall_normal=self.wall_normal.to(device, non_blocking=non_blocking),
            half_width=self.half_width.to(device, non_blocking=non_blocking),
        )
