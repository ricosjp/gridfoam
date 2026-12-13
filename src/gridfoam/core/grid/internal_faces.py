from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from gridfoam.core.grid._fluxel_geometry import FluxelGeometry


@dataclass(frozen=True)
class InternalFaces:
    """Interpolation weights and hanging-node data for internal faces.

    Fields suffixed ``_s`` omit immersed cuts; length ``[Fs]`` not ``[F]``.
    ``hang_*`` are 2:1 faces whose center is offset from the owner--neighbour
    segment, ``[Fh]``.
    """

    single_mask: Bool[Tensor, " F"]
    single_idx: Int[Tensor, " Fs"]
    owner_s: Int[Tensor, " Fs"]
    neighbour_s: Int[Tensor, " Fs"]
    w_s: Float[Tensor, " Fs"]
    Sf_s: Float[Tensor, " Fs 3"]
    mag_Sf_s: Float[Tensor, " Fs"]
    delta_coeffs_s: Float[Tensor, " Fs"]
    delta_s: Float[Tensor, " Fs 3"]
    neighbour_shift_s: Float[Tensor, " Fs 3"]

    hang_idx: Int[Tensor, " Fh"]
    hang_offset: Float[Tensor, " Fh 3"]
    hang_move_O: Float[Tensor, " Fh 3"]
    hang_move_N: Float[Tensor, " Fh 3"]
    hang_cell_mask: Bool[Tensor, " C"]

    @classmethod
    def from_geometry(
        cls, geo: FluxelGeometry, *, is_immersed: Bool[Tensor, " F"]
    ) -> InternalFaces:
        owner, neighbour, axis = geo.owner, geo.neighbour, geo.axis
        centers, Sf, face_centers = geo.cell_centers, geo.Sf, geo.face_centers
        device = owner.device

        single_mask = ~is_immersed
        single_idx = torch.nonzero(single_mask, as_tuple=True)[0]
        owner_s, neighbour_s = owner[single_idx], neighbour[single_idx]
        axis_s = axis[single_idx]
        fc_s = face_centers[single_idx]

        center_O, center_N = centers[owner_s], centers[neighbour_s]
        rows = torch.arange(single_idx.shape[0], device=device)
        # Fluxel puts the owner on the minus side.  Only a face across a
        # periodic seam has its neighbour behind the owner; use the
        # neighbour's image one domain length further on.
        behind = (center_N - center_O)[rows, axis_s] < 0
        shift = torch.zeros_like(center_N)
        shift[rows, axis_s] = torch.where(
            behind,
            geo.domain_extent[axis_s],
            torch.zeros_like(rows, dtype=shift.dtype),
        )
        center_N = center_N + shift
        Sf_s = Sf[single_idx]
        mag_Sf_s = torch.linalg.vector_norm(Sf_s, dim=1)
        # Project onto the physical face normal rather than indexing by the
        # logical Fluxel axis so cylindrical meshes (where cell centers are
        # Cartesian and axes 0, 1 are r, theta) get exact normal spacings.
        normal = Sf_s / mag_Sf_s[:, None]
        d_n = torch.abs(((center_N - center_O) * normal).sum(dim=1))
        w_s = torch.abs(((center_N - fc_s) * normal).sum(dim=1)) / d_n
        delta_coeffs_s = 1.0 / d_n

        centroid = w_s[:, None] * center_O + (1 - w_s)[:, None] * center_N
        offset = fc_s - centroid
        hang_mask = geo.cell_levels[owner_s] != geo.cell_levels[neighbour_s]
        hang_idx = torch.nonzero(hang_mask, as_tuple=True)[0]

        move_O = fc_s[hang_mask] - center_O[hang_mask]
        move_N = fc_s[hang_mask] - center_N[hang_mask]
        # Project onto the face plane orthogonal to the face normal.
        hang_normal = normal[hang_mask]
        move_O = (
            move_O
            - (move_O * hang_normal).sum(dim=1, keepdim=True) * hang_normal
        )
        move_N = (
            move_N
            - (move_N * hang_normal).sum(dim=1, keepdim=True) * hang_normal
        )

        hang_cell_mask = torch.zeros(
            centers.shape[0], dtype=torch.bool, device=device
        )
        hang_cell_mask[owner_s[hang_mask]] = True
        hang_cell_mask[neighbour_s[hang_mask]] = True

        return InternalFaces(
            single_mask=single_mask,
            single_idx=single_idx,
            owner_s=owner_s,
            neighbour_s=neighbour_s,
            w_s=w_s,
            Sf_s=Sf_s,
            mag_Sf_s=mag_Sf_s,
            delta_coeffs_s=delta_coeffs_s,
            delta_s=center_N - center_O,
            neighbour_shift_s=shift,
            hang_idx=hang_idx,
            hang_offset=offset[hang_idx],
            hang_move_O=move_O,
            hang_move_N=move_N,
            hang_cell_mask=hang_cell_mask,
        )

    @property
    def num_single_faces(self) -> int:
        return self.single_idx.shape[0]

    @property
    def num_hanging_faces(self) -> int:
        return self.hang_idx.shape[0]

    def to(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> InternalFaces:
        return InternalFaces(
            single_mask=self.single_mask.to(device, non_blocking=non_blocking),
            single_idx=self.single_idx.to(device, non_blocking=non_blocking),
            owner_s=self.owner_s.to(device, non_blocking=non_blocking),
            neighbour_s=self.neighbour_s.to(device, non_blocking=non_blocking),
            w_s=self.w_s.to(device, non_blocking=non_blocking),
            Sf_s=self.Sf_s.to(device, non_blocking=non_blocking),
            mag_Sf_s=self.mag_Sf_s.to(device, non_blocking=non_blocking),
            delta_coeffs_s=self.delta_coeffs_s.to(
                device, non_blocking=non_blocking
            ),
            delta_s=self.delta_s.to(device, non_blocking=non_blocking),
            neighbour_shift_s=self.neighbour_shift_s.to(
                device, non_blocking=non_blocking
            ),
            hang_idx=self.hang_idx.to(device, non_blocking=non_blocking),
            hang_offset=self.hang_offset.to(device, non_blocking=non_blocking),
            hang_move_O=self.hang_move_O.to(device, non_blocking=non_blocking),
            hang_move_N=self.hang_move_N.to(device, non_blocking=non_blocking),
            hang_cell_mask=self.hang_cell_mask.to(
                device, non_blocking=non_blocking
            ),
        )
