from __future__ import annotations

from typing import TYPE_CHECKING, Any

from jaxtyping import Float, Int
from torch import Tensor

if TYPE_CHECKING:
    type GridFaceOrder = Any
    type CachedAgglomeration = Any


class GridDerivedCache:
    """Mutable caches derived from a Grid."""

    def __init__(self) -> None:
        self._lsq_face_idx: Int[Tensor, " Flsq"] | None = None
        self._lsq_ata_inv: Float[Tensor, " C 3 3"] | None = None
        self._gamg_agglomeration: CachedAgglomeration | None = None
        self._ldu_face_order: GridFaceOrder | None = None

    @property
    def lsq_face_idx(self) -> Int[Tensor, " Flsq"] | None:
        """Cached least-squares face indices with shape ``[Flsq]``."""
        return self._lsq_face_idx

    def cache_lsq_face_idx(self, value: Int[Tensor, " Flsq"]) -> None:
        """Cache least-squares face indices with shape ``[Flsq]``.

        Parameters
        ----------
        value : torch.Tensor
            Least-squares face indices with shape ``[Flsq]``.
        """
        self._lsq_face_idx = value

    @property
    def lsq_ata_inv(self) -> Float[Tensor, " C 3 3"] | None:
        """Cached least-squares ATA inverse with shape ``[C, 3, 3]``."""
        return self._lsq_ata_inv

    def cache_lsq_ata_inv(self, value: Float[Tensor, " C 3 3"]) -> None:
        """Cache least-squares ATA inverse with shape ``[C, 3, 3]``.

        Parameters
        ----------
        value : torch.Tensor
            Least-squares ATA inverse with shape ``[C, 3, 3]``.
        """
        self._lsq_ata_inv = value

    @property
    def gamg_agglomeration(self) -> CachedAgglomeration | None:
        """Cached GAMG agglomeration."""
        return self._gamg_agglomeration

    def cache_gamg_agglomeration(
        self, value: CachedAgglomeration | None
    ) -> None:
        """Cache GAMG agglomeration.

        Parameters
        ----------
        value : CachedAgglomeration or None
            Agglomeration to store, or ``None`` to clear the cache.
        """
        self._gamg_agglomeration = value

    @property
    def ldu_face_order(self) -> GridFaceOrder | None:
        """Cached reorder of single-sided faces into an LDU graph."""
        return self._ldu_face_order

    def cache_ldu_face_order(self, value: GridFaceOrder | None) -> None:
        """Cache the reorder of single-sided faces into an LDU graph.

        Parameters
        ----------
        value : GridFaceOrder or None
            Face order to store, or ``None`` to clear the cache.
        """
        self._ldu_face_order = value
