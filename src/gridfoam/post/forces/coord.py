"""Orthonormal coordinates for force and moment projections."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Float

from gridfoam.meta.config import DragLiftCoord, DragPitchCoord, ForceCoord
from gridfoam.meta.enums import ForceCoordMode


def normalize_vector(
    arr: Float[torch.Tensor, " 3"],
) -> Float[torch.Tensor, " 3"]:
    """Normalize a finite vector, rejecting zero or near-zero magnitude.

    Parameters
    ----------
    arr : torch.Tensor
        Vector to normalize.

    Returns
    -------
    torch.Tensor
        ``arr`` divided by its magnitude.

    Raises
    ------
    ValueError
        ``arr`` is non-finite or its magnitude is near zero.
    """
    norm = torch.linalg.vector_norm(arr)
    if not torch.isfinite(arr).all() or norm <= torch.finfo(arr.dtype).eps:
        raise ValueError(
            "force coordinate directions must be finite and independent"
        )
    return arr / norm


@dataclass(frozen=True)
class OrthonormalCoord:
    """Orthonormal basis for force and moment coefficients.

    ``e1`` is drag/roll, ``e2`` is side/pitch, and ``e3`` is lift/yaw.
    """

    e1: Float[torch.Tensor, " 3"]  # drag / roll
    e2: Float[torch.Tensor, " 3"]  # side / pitch
    e3: Float[torch.Tensor, " 3"]  # lift / yaw

    @classmethod
    def from_local_coord(cls, local_coord: ForceCoord) -> OrthonormalCoord:
        """Build a right-handed basis from the configured directions.

        Parameters
        ----------
        local_coord : ForceCoord
            Drag/lift or drag/pitch directions.

        Returns
        -------
        OrthonormalCoord
            Right-handed basis from those directions.
        """
        match local_coord.mode:
            case ForceCoordMode.DRAG_LIFT:
                assert isinstance(local_coord, DragLiftCoord)
                e1 = normalize_vector(
                    torch.tensor(local_coord.drag_dir, dtype=torch.float64)
                )
                lift = torch.tensor(local_coord.lift_dir, dtype=torch.float64)
                e3_raw = lift - e1 * (lift @ e1)
                e3 = normalize_vector(e3_raw)
                e2 = torch.linalg.cross(e3, e1)

            case ForceCoordMode.DRAG_PITCH:
                assert isinstance(local_coord, DragPitchCoord)
                e1 = normalize_vector(
                    torch.tensor(local_coord.drag_dir, dtype=torch.float64)
                )
                pitch = torch.tensor(
                    local_coord.pitch_axis, dtype=torch.float64
                )
                e2_raw = pitch - e1 * (pitch @ e1)
                e2 = normalize_vector(e2_raw)
                e3 = torch.linalg.cross(e1, e2)
        return cls(
            e1=e1,
            e2=e2,
            e3=e3,
        )

    def on_device(
        self,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> OrthonormalCoord:
        """Return basis vectors with the requested dtype and device.

        Parameters
        ----------
        dtype : torch.dtype
            Dtype of the returned basis.
        device : torch.device
            Device of the returned basis.

        Returns
        -------
        OrthonormalCoord
            The same directions on ``dtype`` and ``device``.
        """
        return OrthonormalCoord(
            e1=self.e1.to(dtype=dtype, device=device),
            e2=self.e2.to(dtype=dtype, device=device),
            e3=self.e3.to(dtype=dtype, device=device),
        )
