"""One scalar LDU matrix, in OpenFOAM addressing order.

Each face is stored so that its lower cell index is below its upper cell
index, then faces are grouped by the lower cell. ``amul`` therefore reads

``A[upper] += lower * psi[lower]``, ``A[lower] += upper * psi[upper]``.

Without autograd, ``amul`` and ``tmul`` evaluate the same sums as one
CSR sparse matrix-vector product. The CSR pattern is cached on the graph
and the CSR values on the system, so a Krylov solve builds them once.
When the coefficients or the unknown need gradients, the scatter form
above is used so differentiation is unchanged.

The off-diagonal graph is the single-sided internal faces. Immersed cuts
are boundary sides: their diagonals arrive through ``internal_coeffs``
and their stored ``upper`` / ``lower`` entries are ignored. The fine grid
caches :class:`GridFaceOrder`, which holds that graph. A coarse matrix
owns the graph built with :meth:`LduSystem.from_couplings`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import cached_property

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.matrix import FvMatrix

type Component = tuple[int, ...]
"""Index of one unknown. ``()`` selects a scalar field."""


@dataclass(frozen=True)
class LduGraph:
    """Lower and upper cell of each off-diagonal face.

    Faces already have the lower cell index below the upper cell index,
    and faces with the same lower cell are grouped. Every
    :class:`LduSystem` holds one graph, on the fine grid and on each
    coarse GAMG level. Krylov methods do not read it: they call
    :meth:`LduSystem.amul` and :meth:`LduSystem.tmul`.

    Attributes
    ----------
    lower_addr, upper_addr : torch.Tensor
        Lower and upper cell of each face.
    """

    lower_addr: Int[Tensor, " Fs"]
    upper_addr: Int[Tensor, " Fs"]

    @cached_property
    def csr(self) -> CsrPattern:
        """Off-diagonal pattern in CSR row order, built once per graph."""
        return CsrPattern.of(self.lower_addr, self.upper_addr)

    @cached_property
    def forward_levels(self) -> tuple[Int[Tensor, " _"], ...]:
        """Faces of the forward substitution, one batch per wavefront.

        A forward sweep reads a face's lower cell and writes its upper
        cell, so a cell is final once every face that writes it is done.
        Batch ``k`` holds the faces whose lower cell becomes final after
        ``k`` batches; the faces of one batch never read a cell another
        face of the batch writes, so each batch is one vectorized update.
        The number of batches is the longest dependency chain, about the
        sum of the cell counts along each axis, instead of the number of
        cells.
        """
        level = _wavefront(self.lower_addr, self.upper_addr)
        return _batches(level[self.lower_addr])

    @cached_property
    def backward_levels(self) -> tuple[Int[Tensor, " _"], ...]:
        """Faces of the backward substitution, one batch per wavefront.

        A backward sweep reads the upper cell and writes the lower cell;
        batches are ordered as in :attr:`forward_levels` with the two
        ends exchanged.
        """
        level = _wavefront(self.upper_addr, self.lower_addr)
        return _batches(level[self.upper_addr])


@dataclass(frozen=True)
class CsrPattern:
    """CSR rows of the off-diagonal entries of an :class:`LduGraph`.

    Entry ``k`` of the concatenation ``[lower, upper]`` sits at row
    ``[upper_addr, lower_addr][k]`` and column
    ``[lower_addr, upper_addr][k]``. ``perm`` sorts those entries by row,
    and stably, so each row keeps the face order.

    Attributes
    ----------
    row_counts : torch.Tensor
        Off-diagonal entries per row, up to the largest addressed cell.
    col_indices : torch.Tensor
        Column of each entry in CSR order, shape ``[2 Fs]``.
    perm : torch.Tensor
        Position in ``[lower, upper]`` of each CSR entry, shape ``[2 Fs]``.
    """

    row_counts: Int[Tensor, " _"]
    col_indices: Int[Tensor, " Fs2"]
    perm: Int[Tensor, " Fs2"]

    @classmethod
    def of(
        cls, lower_addr: Int[Tensor, " Fs"], upper_addr: Int[Tensor, " Fs"]
    ) -> CsrPattern:
        """Sort the off-diagonal entries of one graph by row.

        Parameters
        ----------
        lower_addr, upper_addr : torch.Tensor
            Lower and upper cell of each face, shape ``[Fs]``.

        Returns
        -------
        CsrPattern
            Rows, columns and value permutation of the entries.
        """
        rows = torch.cat((upper_addr, lower_addr))
        cols = torch.cat((lower_addr, upper_addr))
        perm = torch.argsort(rows, stable=True)
        return cls(torch.bincount(rows), cols[perm], perm)

    def matrix(
        self,
        row_values: Float[Tensor, " Fs"],
        col_values: Float[Tensor, " Fs"],
        n_cells: int,
    ) -> Float[Tensor, "C C"]:
        """Sparse CSR matrix of the off-diagonal coefficients.

        Parameters
        ----------
        row_values : torch.Tensor
            Value at ``(upper_addr, lower_addr)`` of each face.
        col_values : torch.Tensor
            Value at ``(lower_addr, upper_addr)`` of each face.
        n_cells : int
            Number of rows and columns.

        Returns
        -------
        Tensor
            ``n_cells x n_cells`` sparse CSR matrix with zero diagonal.
        """
        counts = self.row_counts
        crow = counts.new_zeros(n_cells + 1)
        crow[1 : counts.shape[0] + 1] = torch.cumsum(counts, 0)
        crow[counts.shape[0] + 1 :] = crow[counts.shape[0]]
        values = torch.cat((row_values, col_values))[self.perm]
        with warnings.catch_warnings():
            # torch flags sparse CSR as beta; addmv on it is stable.
            warnings.filterwarnings(
                "ignore", message="Sparse CSR tensor support is in beta"
            )
            return torch.sparse_csr_tensor(
                crow, self.col_indices, values, (n_cells, n_cells)
            )


def _wavefront(
    source: Int[Tensor, " F"], target: Int[Tensor, " F"]
) -> Int[Tensor, " C"]:
    """Longest chain of faces ``source -> target`` that ends at each cell.

    Cells no face writes are level ``0``.  Each pass is one vectorized
    scatter, and the loop stops after the longest chain is found.
    """
    num_cells = int(torch.maximum(source.max(), target.max())) + 1
    level = torch.zeros(num_cells, dtype=torch.long, device=source.device)
    while True:
        updated = level.scatter_reduce(
            0, target, level[source] + 1, reduce="amax", include_self=True
        )
        if torch.equal(updated, level):
            return level
        level = updated


def _batches(face_level: Int[Tensor, " F"]) -> tuple[Int[Tensor, " _"], ...]:
    """Face indices grouped by level, lowest level first."""
    order = torch.argsort(face_level, stable=True)
    counts = torch.bincount(face_level).tolist()
    return tuple(part for part in torch.split(order, counts) if part.numel())


@dataclass(frozen=True)
class GridFaceOrder:
    """Cached reorder of single-sided mesh faces into an :class:`LduGraph`.

    The mesh stores each single face as owner and neighbour. This object
    records the exchange of those ends and the grouping by lower cell,
    then keeps the resulting graph. It is built once for a fine grid.
    A coarse GAMG matrix has no mesh faces and builds an :class:`LduGraph`
    in :meth:`LduSystem.from_couplings` instead.

    Attributes
    ----------
    swap : torch.Tensor
        True where ``owner_s > neighbour_s``.
    order : torch.Tensor
        Stable grouping of the oriented faces by the lower cell.
    graph : LduGraph
        Cell indices in that order.
    """

    swap: Bool[Tensor, " Fs"]
    order: Int[Tensor, " Fs"]
    graph: LduGraph

    @classmethod
    def for_grid(cls, grid: IGrid) -> GridFaceOrder:
        """Return the fine-grid order, building and caching it once.

        Parameters
        ----------
        grid : IGrid
            Fine grid whose single-sided faces are ordered.

        Returns
        -------
        GridFaceOrder
            Cached order for ``grid``.
        """
        cached = grid.cache.ldu_face_order
        if cached is not None and cached.order.device == grid.device:
            return cached
        internal = grid.internal
        owner, neighbour = internal.owner_s, internal.neighbour_s
        swap = owner > neighbour
        lower_addr = torch.where(swap, neighbour, owner)
        upper_addr = torch.where(swap, owner, neighbour)
        order = torch.argsort(lower_addr, stable=True)
        graph = LduGraph(lower_addr[order], upper_addr[order])
        face_order = cls(swap, order, graph)
        grid.cache.cache_ldu_face_order(face_order)
        return face_order

    def orient(
        self, upper: Float[Tensor, " Fs"], lower: Float[Tensor, " Fs"]
    ) -> tuple[Float[Tensor, " Fs"], Float[Tensor, " Fs"]]:
        """Return single-sided coefficients in LDU order.

        ``upper`` and ``lower`` follow ``internal.single_idx``. Where
        ``swap`` is true, the coefficients exchange ends, then both are
        indexed by ``order``. :meth:`LduSystem.from_matrix` calls this
        for every fine-grid solve, including Krylov and the finest GAMG
        level. Coarse levels order their own coefficients in
        :meth:`LduSystem.from_couplings`.

        Parameters
        ----------
        upper : Tensor
            Single-face upper coefficient in mesh order, shape ``[Fs]``.
        lower : Tensor
            Single-face lower coefficient in mesh order, shape ``[Fs]``.

        Returns
        -------
        upper : Tensor
            Upper coefficient in LDU face order, shape ``[Fs]``.
        lower : Tensor
            Lower coefficient in LDU face order, shape ``[Fs]``.
        """
        oriented_upper = torch.where(self.swap, lower, upper)
        oriented_lower = torch.where(self.swap, upper, lower)
        return oriented_upper[self.order], oriented_lower[self.order]

    def reorder(self, values: Float[Tensor, " Fs"]) -> Float[Tensor, " Fs"]:
        """Return one value per single face in LDU face order.

        A value has no owner or neighbour end, so only ``order`` is
        applied. GAMG face-area-pair weights from ``internal.mag_Sf_s``
        use this. Krylov solves do not.

        Parameters
        ----------
        values : Tensor
            One mesh-ordered value per single face, shape ``[Fs]``.

        Returns
        -------
        Tensor
            Reorders ``values`` with ``order``.
        """
        return values[self.order]


@dataclass(frozen=True)
class LduSystem:
    """Scalar LDU coefficients on one :class:`LduGraph`.

    ``diag`` is a cell vector. ``upper`` and ``lower`` follow ``graph``:
    the lower cell index of each face is below its upper cell index, and
    faces are grouped by the lower cell.

    Attributes
    ----------
    diag, upper, lower : torch.Tensor
        Coefficients. A fine system keeps them on the autograd graph.
    graph : LduGraph
        Face connections. A fine system shares the grid cache.
    """

    diag: Float[Tensor, " C"]
    upper: Float[Tensor, " Fs"]
    lower: Float[Tensor, " Fs"]
    graph: LduGraph

    @classmethod
    def from_matrix(
        cls, matrix: FvMatrix, component: Component = ()
    ) -> LduSystem:
        """Build one component, including its boundary diagonals.

        Off-diagonal coefficients are the single-sided internal faces.
        ``diag``, ``upper``, and ``lower`` stay differentiable.

        Parameters
        ----------
        matrix : FvMatrix
            Volume-integrated operator that supplies the coefficients.
        component : Component, optional
            Unknown to extract, where an empty index selects a scalar
            field.

        Returns
        -------
        LduSystem
            Scalar system for ``component``.

        Raises
        ------
        ValueError
            Raised when ``component`` is empty and a boundary diagonal
            is stored per component.
        """
        diag = matrix.diag.clone()
        for entry in matrix.internal_coeffs:
            diag = diag.index_add(
                0, entry.cells, _boundary_coeff(entry.coeffs, component)
            )
        internal = matrix.grid.internal
        face_order = GridFaceOrder.for_grid(matrix.grid)
        upper, lower = face_order.orient(
            matrix.upper[internal.single_idx],
            matrix.lower[internal.single_idx],
        )
        return cls(diag, upper, lower, face_order.graph)

    @classmethod
    def from_couplings(
        cls,
        diag: Float[Tensor, " C"],
        lower_addr: Int[Tensor, " F"],
        upper_addr: Int[Tensor, " F"],
        upper: Float[Tensor, " F"],
        lower: Float[Tensor, " F"],
    ) -> LduSystem:
        """Sort couplings by the lower cell and pack a new graph.

        The addresses do not need to be ordered. The returned graph
        belongs to this system and is not the fine-grid cache.

        Parameters
        ----------
        diag : Tensor
            Cell diagonal, shape ``[C]``.
        lower_addr : Tensor
            Lower cell of each face, shape ``[F]``.
        upper_addr : Tensor
            Upper cell of each face, shape ``[F]``.
        upper : Tensor
            Upper off-diagonal of each face, shape ``[F]``.
        lower : Tensor
            Lower off-diagonal of each face, shape ``[F]``.

        Returns
        -------
        LduSystem
            System whose faces are grouped by the lower cell.
        """
        order = torch.argsort(lower_addr, stable=True)
        graph = LduGraph(lower_addr[order], upper_addr[order])
        return cls(diag, upper[order], lower[order], graph)

    @property
    def n_cells(self) -> int:
        """Number of scalar cell equations."""
        return self.diag.shape[0]

    @property
    def n_faces(self) -> int:
        """Number of off-diagonal face couplings."""
        return self.upper.shape[0]

    @property
    def lower_addr(self) -> Int[Tensor, " Fs"]:
        """Lower cell of each face."""
        return self.graph.lower_addr

    @property
    def upper_addr(self) -> Int[Tensor, " Fs"]:
        """Upper cell of each face."""
        return self.graph.upper_addr

    @cached_property
    def _off_diagonal(self) -> Float[Tensor, "C C"]:
        """CSR off-diagonal part of ``A``, built on first use."""
        return self.graph.csr.matrix(self.lower, self.upper, self.n_cells)

    @cached_property
    def _off_diagonal_transpose(self) -> Float[Tensor, "C C"]:
        """CSR off-diagonal part of ``A`` transpose, built on first use."""
        return self.graph.csr.matrix(self.upper, self.lower, self.n_cells)

    def _scatter(self, psi: Float[Tensor, " C"]) -> bool:
        """Whether a product keeps the differentiable scatter form."""
        return torch.is_grad_enabled() and (
            psi.requires_grad
            or self.upper.requires_grad
            or self.lower.requires_grad
        )

    def amul(self, psi: Float[Tensor, " C"]) -> Float[Tensor, " C"]:
        """Return ``A psi`` without coupled boundary sides.

        Parameters
        ----------
        psi : Tensor
            Scalar unknown, shape ``[C]``.

        Returns
        -------
        Tensor
            Matrix-vector product ``A psi``, with shape ``[C]``.
        """
        return self._multiply(psi, transpose=False)

    def tmul(self, psi: Float[Tensor, " C"]) -> Float[Tensor, " C"]:
        """Return ``A^T psi`` without coupled boundary sides.

        Parameters
        ----------
        psi : Tensor
            Scalar unknown, shape ``[C]``.

        Returns
        -------
        Tensor
            Product of ``A`` transpose with ``psi``, shape ``[C]``.
        """
        return self._multiply(psi, transpose=True)

    def _multiply(
        self, psi: Float[Tensor, " C"], *, transpose: bool
    ) -> Float[Tensor, " C"]:
        """Transposition swaps only the off-diagonal coefficients."""
        result = self.diag * psi
        if self.n_faces == 0:
            return result
        if not self._scatter(psi):
            off_diag = (
                self._off_diagonal_transpose
                if transpose
                else self._off_diagonal
            )
            return torch.addmv(result, off_diag, psi)
        lower, upper = (
            (self.upper, self.lower) if transpose else (self.lower, self.upper)
        )
        result = result.index_add(
            0, self.upper_addr, lower * psi[self.lower_addr]
        )
        return result.index_add(
            0, self.lower_addr, upper * psi[self.upper_addr]
        )

    def sum_a(self) -> Float[Tensor, " C"]:
        """Return the row sums of the uncoupled coefficients."""
        total = self.diag.clone()
        if self.n_faces == 0:
            return total
        total = total.index_add(0, self.upper_addr, self.lower)
        return total.index_add(0, self.lower_addr, self.upper)

    def without_grad(self) -> LduSystem:
        """Return coefficients detached from the autograd graph."""
        return LduSystem(
            self.diag.detach(),
            self.upper.detach(),
            self.lower.detach(),
            self.graph,
        )

    def transposed(self) -> LduSystem:
        """Return the system whose ``amul`` applies ``A`` transpose."""
        return LduSystem(self.diag, self.lower, self.upper, self.graph)


def scalar_source(
    matrix: FvMatrix, component: Component = ()
) -> Float[Tensor, " C"]:
    """Return the source of one component, shape ``[C]``.

    Parameters
    ----------
    matrix : FvMatrix
        Field matrix that owns the source.
    component : Component, optional
        Unknown to extract, where an empty index selects a scalar field.

    Returns
    -------
    Tensor
        Source of that component, shape ``[C]``.
    """
    source = matrix.source
    if component == ():
        return source
    return source[(slice(None), *component)].contiguous()


def _boundary_coeff(
    coeffs: Float[Tensor, " Fp"] | Float[Tensor, " Fp *s"],
    component: Component,
) -> Float[Tensor, " Fp"]:
    """One component of a boundary diagonal, or the shared coefficient."""
    if coeffs.ndim == 1:
        return coeffs
    if component == ():
        raise ValueError("per-component boundary diagonals need a component")
    return coeffs[(slice(None), *component)]
