"""Volume-integrated finite-volume matrices and algebraic constraints."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from gridfoam.core.grid.components import CellComponents
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.utils.broadcast import broadcast_to


@dataclass(frozen=True)
class InternalCoeffs:
    """Boundary diagonal of one boundary side.

    OpenFOAM ``fvMatrix::internalCoeffs``.  ``coeffs`` multiplies the
    adjacent cell value and is added to that cell's diagonal.  Shape
    ``[Fp]`` when every component shares the coefficient, otherwise
    ``[Fp, *s]``.  The explicit boundary source stays in
    ``FvMatrix.source``.

    Attributes
    ----------
    cells : torch.Tensor
        Adjacent fluid cell of each face, ``[Fp]``.
    coeffs : torch.Tensor
        Diagonal coefficient of each face.
    """

    cells: Int[Tensor, " Fp"]
    coeffs: Float[Tensor, " Fp *s"]


@dataclass(frozen=True)
class FvMatrix:
    """Finite-volume system ``A psi = source`` for a cell field.

    Use ``multiply`` to apply the operator and ``residual`` to evaluate
    ``source - A psi``. Each operation includes the boundary diagonal.

    Attributes
    ----------
    grid : IGrid
        Defines the cell order and the owner and neighbour of each face.
    diag : torch.Tensor
        Cell diagonal shared by all components, ``[C]``, excluding the
        contributions in ``internal_coeffs``.
    upper : torch.Tensor
        Coefficient of the neighbour value in the owner row, ``[F]``.
    lower : torch.Tensor
        Coefficient of the owner value in the neighbour row, ``[F]``.
    source : torch.Tensor
        Right-hand side including explicit boundary terms, ``[C, *s]``.
    face_flux_correction : torch.Tensor or None
        Explicit flux correction on uncut internal faces, ``[Fs, *s]``.
    internal_coeffs : tuple of InternalCoeffs
        Contributions to the diagonal by patch side. Each side stores
        shared ``[Fp]`` or component-specific ``[Fp, *s]`` coefficients.
    residual_regions : CellComponents or None
        For a pressure or potential solve, check the residual separately
        in each connected region. Other equations use the whole grid.

    Notes
    -----
    Coefficients and sources are volume-integrated. For a transport
    equation their units are ``volume/time`` and ``[psi]*volume/time``,
    respectively. Matrix arithmetic assumes compatible units because the
    tensors carry no dimension metadata.

    Examples
    --------
    Add a unit source to a scalar equation and check its residual at zero.

    >>> import torch
    >>> from gridfoam.fv import FvMatrix
    >>> from gridfoam.runner import prepare_flow_problem
    >>> path = "examples/optimize/lid_velocity/case.yaml"
    >>> grid = prepare_flow_problem(path).grid
    >>> matrix = FvMatrix.zeros(grid, ())
    >>> rhs = torch.ones_like(matrix.source)
    >>> loaded = matrix.add_source(rhs)
    >>> loaded.residual(torch.zeros_like(rhs)).equal(rhs)
    True
    >>> matrix.source.count_nonzero().item()
    0
    """

    grid: IGrid
    diag: Float[Tensor, " C"]
    upper: Float[Tensor, " F"]
    lower: Float[Tensor, " F"]
    source: Float[Tensor, " C *s"]
    face_flux_correction: Float[Tensor, " Fs *s"] | None = None
    internal_coeffs: tuple[InternalCoeffs, ...] = ()
    residual_regions: CellComponents | None = None

    # ------------------------------------------------------------------
    @classmethod
    def zeros(cls, grid: IGrid, component_shape: tuple[int, ...]) -> FvMatrix:
        """Operator with a zero diagonal, off-diagonal and source.

        Parameters
        ----------
        grid : IGrid
            Grid that sizes the coefficients.
        component_shape : tuple of int
            Shape of one cell unknown, excluding the cell axis.

        Returns
        -------
        FvMatrix
            A zero operator on ``grid``.
        """
        dtype, device = grid.dtype, grid.device
        return cls(
            grid,
            torch.zeros(grid.num_cells, dtype=dtype, device=device),
            torch.zeros(grid.num_internal_faces, dtype=dtype, device=device),
            torch.zeros(grid.num_internal_faces, dtype=dtype, device=device),
            torch.zeros(
                (grid.num_cells, *component_shape), dtype=dtype, device=device
            ),
        )

    @property
    def component_shape(self) -> tuple[int, ...]:
        """Shape of one cell unknown, excluding the cell axis."""
        return tuple(self.source.shape[1:])

    def with_internal_coeffs(
        self, cells: Int[Tensor, " Fp"], coeffs: Float[Tensor, " Fp *s"]
    ) -> FvMatrix:
        """Append ``internalCoeffs`` for one boundary side.

        Parameters
        ----------
        cells : Tensor
            Adjacent fluid cell of each face, shape ``[Fp]``.
        coeffs : Tensor
            Diagonal coefficient of each face, ``[Fp]`` or ``[Fp, *s]``.

        Returns
        -------
        FvMatrix
            This operator with that boundary diagonal appended.
        """
        entry = InternalCoeffs(cells, coeffs)
        return replace(self, internal_coeffs=(*self.internal_coeffs, entry))

    def with_patch(
        self,
        cells: Int[Tensor, " Fp"],
        scale: Float[Tensor, " Fp"],
        internal: Float[Tensor, " Fp *s"],
        boundary: Float[Tensor, " Fp *s"],
    ) -> FvMatrix:
        """Add one boundary side of a linearized boundary condition.

        Add ``scale * internal`` to the boundary diagonal and subtract
        ``scale * boundary`` from the source.
        ``scale`` is the face flux of a convection matrix or
        ``gamma |Sf|`` of a Laplacian.  An empty side is a no-op.

        Parameters
        ----------
        cells : Tensor
            Adjacent fluid cells of this side, shape ``[Fp]``.
        scale : Tensor
            Face flux, or ``gamma |Sf|`` of a Laplacian, shape ``[Fp]``.
        internal : Tensor
            Coefficient of the adjacent cell value, shape ``[Fp, *s]``.
        boundary : Tensor
            Explicit boundary contribution, shape ``[Fp, *s]``.

        Returns
        -------
        FvMatrix
            Operator with the scaled boundary diagonal and source, or
            this matrix when ``cells`` is empty.
        """
        if cells.numel() == 0:
            return self
        matrix = self.with_internal_coeffs(
            cells, broadcast_to(scale, internal) * internal
        )
        addition = -broadcast_to(scale, boundary) * boundary
        return replace(
            matrix, source=matrix.source.index_add(0, cells, addition)
        )

    def set_values(
        self, cells: Int[Tensor, " n"], values: Float[Tensor, " n *s"]
    ) -> FvMatrix:
        """Fix cells to ``values``, OpenFOAM ``fvMatrix::setValues``.

        Each neighbour equation loses that coupling and gains it as an
        explicit source.  The fixed row becomes ``diag * psi = diag * value``.
        Boundary diagonals of those cells are cleared.

        Parameters
        ----------
        cells : Tensor
            Cells fixed to prescribed values, shape ``[n]``.
        values : Tensor
            Prescribed values, shape ``[n, *s]``.

        Returns
        -------
        FvMatrix
            Operator with those cells fixed, or this matrix when
            ``cells`` is empty.
        """
        if cells.numel() == 0:
            return self
        grid = self.grid
        fixed = torch.zeros(
            grid.num_cells, dtype=torch.bool, device=grid.device
        )
        fixed[cells] = True
        owner = grid.owner
        neighbour = grid.neighbour
        owner_fixed = fixed[owner]
        neighbour_fixed = fixed[neighbour]
        value_cell = torch.zeros_like(self.source)
        value_cell[cells] = values
        source = self.source.clone()
        _move_coupling(
            source, neighbour, owner_fixed, self.lower, value_cell[owner]
        )
        _move_coupling(
            source, owner, neighbour_fixed, self.upper, value_cell[neighbour]
        )
        source[cells] = broadcast_to(self.diag[cells], values) * values
        drop = owner_fixed | neighbour_fixed
        return replace(
            self,
            upper=self.upper.masked_fill(drop, 0),
            lower=self.lower.masked_fill(drop, 0),
            source=source,
            internal_coeffs=_clear_fixed(self.internal_coeffs, fixed),
        )

    # ------------------------------------------------------------------
    # Algebra
    # ------------------------------------------------------------------
    def __add__(self, other: FvMatrix) -> FvMatrix:
        """Add coefficients and sources on the same grid."""
        return self._combine_matrix(other, 1)

    def __sub__(self, other: FvMatrix) -> FvMatrix:
        """Subtract one operator from another on the same grid."""
        return self._combine_matrix(other, -1)

    def _combine_matrix(
        self, other: FvMatrix, sign: Literal[1, -1]
    ) -> FvMatrix:
        """Use the same sign for matrix, source, flux and boundary terms."""
        return FvMatrix(
            self.grid,
            self.diag.add(other.diag, alpha=sign),
            self.upper.add(other.upper, alpha=sign),
            self.lower.add(other.lower, alpha=sign),
            self.source.add(other.source, alpha=sign),
            _combine(
                self.face_flux_correction, other.face_flux_correction, sign
            ),
            _combine_internal(
                self.internal_coeffs, other.internal_coeffs, sign
            ),
            residual_regions=self.residual_regions or other.residual_regions,
        )

    def __neg__(self) -> FvMatrix:
        """Negate every coefficient and the source."""
        correction = self.face_flux_correction
        return FvMatrix(
            self.grid,
            -self.diag,
            -self.upper,
            -self.lower,
            -self.source,
            None if correction is None else -correction,
            _combine_internal((), self.internal_coeffs, -1),
            residual_regions=self.residual_regions,
        )

    def __mul__(self, factor: float | Float[Tensor, ""]) -> FvMatrix:
        """Scale the operator (coefficients and source) uniformly."""
        correction = self.face_flux_correction
        return FvMatrix(
            self.grid,
            self.diag * factor,
            self.upper * factor,
            self.lower * factor,
            self.source * factor,
            None if correction is None else correction * factor,
            tuple(
                InternalCoeffs(entry.cells, entry.coeffs * factor)
                for entry in self.internal_coeffs
            ),
            residual_regions=self.residual_regions,
        )

    def __rmul__(self, factor: float | Float[Tensor, ""]) -> FvMatrix:
        """Scale the operator from the left."""
        return self.__mul__(factor)

    def add_source(self, source: Float[Tensor, " C *s"]) -> FvMatrix:
        """Return this operator with ``source`` added to the right-hand side.

        Parameters
        ----------
        source : Tensor
            Volume-integrated source, shape ``[C, *s]``.

        Returns
        -------
        FvMatrix
            A new matrix. This one is unchanged.
        """
        return replace(self, source=self.source + source)

    def sp(self, coeff: Float[Tensor, " C"]) -> FvMatrix:
        """Add an implicit linear source to the diagonal (OpenFOAM ``Sp``).

        Parameters
        ----------
        coeff : torch.Tensor
            Coefficient per cell, ``[C]``. Positive values damp the unknown.

        Returns
        -------
        FvMatrix
            System with ``cell_volumes * coeff`` added to the diagonal.

        Raises
        ------
        ValueError
            The coefficient shape differs from ``[C]``.
        """
        if coeff.shape != (self.grid.num_cells,):
            raise ValueError(
                "Sp coefficient must have one value per cell, "
                + f"got {coeff.shape}"
            )
        return replace(self, diag=self.diag + self.grid.cell_volumes * coeff)

    def susp(
        self, coeff: Float[Tensor, " C"], psi: Float[Tensor, " C *s"]
    ) -> FvMatrix:
        """Treat a linear source implicitly where it damps the solution.

        Parameters
        ----------
        coeff : torch.Tensor
            Coefficient per cell, ``[C]``.
        psi : torch.Tensor
            Current field of shape ``[C, *s]`` for the explicit part.

        Returns
        -------
        FvMatrix
            System with ``V * coeff`` added to the diagonal for non-negative
            coefficients and ``V * coeff * psi`` subtracted from the source
            for negative coefficients (OpenFOAM ``SuSp``).

        Raises
        ------
        ValueError
            ``coeff`` has the wrong shape or ``psi`` differs in shape from
            ``source``.
        """
        if coeff.shape != (self.grid.num_cells,):
            raise ValueError(
                "SuSp coefficient must have one value per cell, "
                + f"got {coeff.shape}"
            )
        if psi.shape != self.source.shape:
            raise ValueError(
                "SuSp unknown shape "
                + f"{tuple(psi.shape)} does not match the source "
                + f"{tuple(self.source.shape)}"
            )
        volume = self.grid.cell_volumes
        implicit = torch.where(coeff >= 0, coeff, torch.zeros_like(coeff))
        explicit = torch.where(coeff < 0, coeff, torch.zeros_like(coeff))
        extra = volume * explicit
        if extra.shape != psi.shape:
            extra = extra.reshape(psi.shape[0], *([1] * (psi.ndim - 1)))
        return replace(
            self,
            diag=self.diag + volume * implicit,
            source=self.source - extra * psi,
        )

    def relaxed(
        self,
        alpha: float,
        psi: Float[Tensor, " C *s"],
    ) -> FvMatrix:
        """Under-relax the equation toward the previous solution.

        Parameters
        ----------
        alpha : float
            Relaxation factor. At one, diagonal dominance is still enforced.
            A non-positive value returns the original matrix.
        psi : torch.Tensor
            Previous solution, ``[C, *s]``.

        Returns
        -------
        FvMatrix
            System with the adjusted diagonal and a source increment of
            ``(D_new - D_old) * psi``. Boundary coefficients stay unchanged.

        Notes
        -----
        Following OpenFOAM ``fvMatrix::relax``, the shared diagonal includes
        the largest absolute boundary coefficient across components before
        enforcing dominance. After division by ``alpha``, the smallest signed
        boundary coefficient is subtracted for each face.
        """
        if alpha <= 0.0:
            return self
        previous = self.diag
        diagonal = previous
        for entry in self.internal_coeffs:
            coeffs = entry.coeffs.reshape(entry.coeffs.shape[0], -1)
            diagonal = diagonal.index_add(0, entry.cells, coeffs.abs().amax(1))
        grid = self.grid
        off = torch.zeros_like(self.diag)
        off = off.index_add(0, grid.owner, self.upper.abs())
        off = off.index_add(0, grid.neighbour, self.lower.abs())
        diagonal = torch.maximum(diagonal.abs(), off) / alpha
        for entry in self.internal_coeffs:
            coeffs = entry.coeffs.reshape(entry.coeffs.shape[0], -1)
            diagonal = diagonal.index_add(0, entry.cells, -coeffs.amin(1))
        increment = broadcast_to(diagonal - previous, psi) * psi
        return replace(self, diag=diagonal, source=self.source + increment)

    # ------------------------------------------------------------------
    # Operators
    # ------------------------------------------------------------------
    def multiply(self, x: Float[Tensor, " C *s"]) -> Float[Tensor, " C *s"]:
        """Matrix-vector product ``A x``.

        Parameters
        ----------
        x : Tensor
            Cell unknown, shape ``[C, *s]``.

        Returns
        -------
        Tensor
            Product ``A x``, the same shape as ``x``.
        """
        grid = self.grid
        x_o, x_n = x[grid.owner], x[grid.neighbour]
        res = broadcast_to(self.diag, x) * x
        res = res + self._boundary_diag_action(x)
        res = res.index_add(0, grid.owner, broadcast_to(self.upper, x_n) * x_n)
        return res.index_add(
            0, grid.neighbour, broadcast_to(self.lower, x_o) * x_o
        )

    def residual(self, x: Float[Tensor, " C *s"]) -> Float[Tensor, " C *s"]:
        """Residual ``b - A x``.

        Parameters
        ----------
        x : Tensor
            Cell unknown, shape ``[C, *s]``.

        Returns
        -------
        Tensor
            Residual of the same shape.
        """
        return self.source - self.multiply(x)

    def D(self) -> Float[Tensor, " C"]:
        """Volume-integrated diagonal including boundary contributions.

        Operator diagonal plus ``cmptAv(internalCoeffs)``.  ``A``
        divides this by the cell volume (OpenFOAM ``fvMatrix::D``).
        """
        diag = self.diag
        for entry in self.internal_coeffs:
            coeffs = entry.coeffs.reshape(entry.coeffs.shape[0], -1)
            diag = diag.index_add(0, entry.cells, coeffs.mean(1))
        return diag

    def A(self) -> Float[Tensor, " C"]:
        """Per-volume diagonal coefficient used to form ``HbyA``.

        Returns ``D / V`` (OpenFOAM ``fvMatrix::A``).
        """
        return self.D() / self.grid.cell_volumes

    def H(self, x: Float[Tensor, " C *s"]) -> Float[Tensor, " C *s"]:
        """Explicit neighbour / source contribution for ``HbyA = rAU * H(U)``.

        Forms ``(b - off-diagonal x) / V``, plus
        ``(cmptAv(internalCoeffs) - internalCoeffs) x / V``.  ``A`` uses
        the component-averaged boundary diagonal, so the part of a
        component-wise coefficient that ``A`` did not use is returned
        here.  A coefficient shared by every component adds nothing
        (OpenFOAM ``fvMatrix::H``).

        Parameters
        ----------
        x : Tensor
            Cell values, shape ``[C, *s]``.

        Returns
        -------
        Tensor
            ``H(x)``, divided by the cell volume.
        """
        volume = broadcast_to(self.grid.cell_volumes, x)
        off_diagonal = (
            self.multiply(x)
            - broadcast_to(self.diag, x) * x
            - self._boundary_diag_action(x)
        )
        return (self.source - off_diagonal + self._boundary_h(x)) / volume

    def H1(self) -> Float[Tensor, " C"]:
        """``-sum_N a_PN / V`` used by the SIMPLEC formulation."""
        h1 = torch.zeros_like(self.diag)
        h1 = h1.index_add(0, self.grid.owner, -self.upper)
        h1 = h1.index_add(0, self.grid.neighbour, -self.lower)
        return h1 / self.grid.cell_volumes

    def transpose(self) -> FvMatrix:
        """Operator whose ``multiply`` computes ``A^T x``."""
        return replace(self, upper=self.lower, lower=self.upper)

    def flux(self, psi: Float[Tensor, " C *s"]) -> Float[Tensor, " Fs *s"]:
        """Face flux implied by the matrix acting on ``psi``.

        On single-sided internal faces: ``upper psi_N - lower psi_O``
        plus the stored explicit correction (OpenFOAM ``fvMatrix::flux``).

        Parameters
        ----------
        psi : Tensor
            Cell values, shape ``[C, *s]``.

        Returns
        -------
        Tensor
            Flux on single-sided internal faces, shape ``(Fs, *s)``.
        """
        internal = self.grid.internal
        psi_o, psi_n = psi[internal.owner_s], psi[internal.neighbour_s]
        upper = broadcast_to(self.upper[internal.single_idx], psi_n)
        lower = broadcast_to(self.lower[internal.single_idx], psi_o)
        out = upper * psi_n - lower * psi_o
        if self.face_flux_correction is not None:
            out = out + self.face_flux_correction
        return out

    # ------------------------------------------------------------------
    # Constraints
    # ------------------------------------------------------------------
    def with_fixed_values(
        self, cells: Int[Tensor, " K"], values: Float[Tensor, " K *s"]
    ) -> FvMatrix:
        """Eliminate prescribed cell values from the linear system.

        Column contributions of fixed cells move to the right-hand side and
        their row/column couplings are removed.  A fixed row keeps its
        diagonal when nonzero; otherwise it becomes ``+-1`` with the sign
        of ``diag.sum()``.  Boundary diagonals of fixed cells are cleared.
        The face-flux correction is dropped because the result is only
        meant for the linear solve (OpenFOAM ``setValues``).

        Parameters
        ----------
        cells : Tensor
            Cells whose values are prescribed, shape ``[K]``.
        values : Tensor
            Prescribed values, shape ``[K, *s]``.

        Returns
        -------
        FvMatrix
            System prepared for the linear solve, or this matrix when
            ``cells`` is empty.
        """
        if cells.numel() == 0:
            return self
        grid = self.grid
        fixed = torch.zeros(
            grid.num_cells, dtype=torch.bool, device=cells.device
        )
        fixed[cells] = True
        prescribed = torch.zeros_like(self.source).index_copy(0, cells, values)
        unit = torch.where(
            self.diag.sum() < 0,
            -torch.ones_like(self.diag),
            torch.ones_like(self.diag),
        )
        constraint_diag = torch.where(self.diag != 0, self.diag, unit)
        connected = fixed[grid.owner] | fixed[grid.neighbour]
        source = self.source.index_add(
            0,
            grid.owner,
            -broadcast_to(self.upper, prescribed[grid.neighbour])
            * prescribed[grid.neighbour],
        ).index_add(
            0,
            grid.neighbour,
            -broadcast_to(self.lower, prescribed[grid.owner])
            * prescribed[grid.owner],
        )
        return FvMatrix(
            grid,
            torch.where(fixed, constraint_diag, self.diag),
            torch.where(connected, torch.zeros_like(self.upper), self.upper),
            torch.where(connected, torch.zeros_like(self.lower), self.lower),
            source.index_copy(
                0, cells, broadcast_to(constraint_diag[cells], values) * values
            ),
            internal_coeffs=_clear_fixed(self.internal_coeffs, fixed),
            residual_regions=self.residual_regions,
        )

    def with_reference(
        self,
        cell: int | Int[Tensor, " R"],
        value: float | Float[Tensor, " R"],
        *,
        source_tolerance: float | Float[Tensor, " R"] = 0.0,
    ) -> FvMatrix:
        """Pin the pressure level in each unanchored component.

        Parameters
        ----------
        cell : int or torch.Tensor
            One reference cell or distinct indices, one per component.
        value : float or torch.Tensor
            Common reference value or one value per selected cell.
        source_tolerance : float or torch.Tensor, optional
            Largest source magnitude treated as rounding noise on a cell
            without any coupling. It applies to no other cell.

        Returns
        -------
        FvMatrix
            Solve-only matrix with matching diagonal and source increments.
            A singleton Neumann region has zero diagonal, so its equation
            is replaced by the reference after checking its source.

        Raises
        ------
        ValueError
            A reference value is non-finite, or an uncoupled cell has a
            non-finite source or tolerance or exceeds ``source_tolerance``.
        """
        idx = torch.as_tensor(cell, device=self.diag.device).reshape(-1)
        levels = torch.as_tensor(
            value, dtype=self.diag.dtype, device=self.diag.device
        ).expand_as(idx)
        d = self.diag[idx]
        limits = torch.as_tensor(
            source_tolerance, dtype=self.diag.dtype, device=self.diag.device
        ).expand_as(idx)
        isolated = d == 0
        source = self.source[idx]
        rows = broadcast_to(isolated, source)
        limits = broadcast_to(limits, source)
        invalid = ~torch.isfinite(source) | ~torch.isfinite(limits)
        excess = source.detach().abs() > limits
        bad_levels = ~torch.isfinite(levels)
        if torch.any(bad_levels) | torch.any(rows & (invalid | excess)):
            if bad_levels.any():
                raise ValueError("non-finite reference value")
            if torch.any(rows & invalid):
                raise ValueError(
                    "non-finite source or tolerance on an isolated cell"
                )
            raise ValueError("nonzero source on an isolated reference cell")
        # The reference replaces the 0 = source row, including its noise.
        kept = torch.where(rows, torch.zeros_like(source), source)
        weight = torch.where(isolated, torch.ones_like(d), d)
        diag = self.diag.index_add(0, idx, weight)
        add = broadcast_to(weight * levels, source).expand_as(source)
        return replace(
            self, diag=diag, source=self.source.index_copy(0, idx, kept + add)
        )

    def _boundary_diag_action(
        self, x: Float[Tensor, " C *s"]
    ) -> Float[Tensor, " C *s"]:
        """``internal_coeffs`` as a diagonal contribution on owning cells."""
        res = torch.zeros_like(x)
        for entry in self.internal_coeffs:
            values = x[entry.cells]
            coeffs = entry.coeffs
            if coeffs.shape != values.shape:
                coeffs = broadcast_to(coeffs, values)
            res = res.index_add(0, entry.cells, coeffs * values)
        return res

    def _boundary_h(self, x: Float[Tensor, " C *s"]) -> Float[Tensor, " C *s"]:
        """``(cmptAv(internalCoeffs) - internalCoeffs) x``.

        OpenFOAM adds this inside ``fvMatrix::H`` after negating the
        component boundary diagonal and adding ``addCmptAvBoundaryDiag``.
        """
        res = torch.zeros_like(x)
        for entry in self.internal_coeffs:
            values = x[entry.cells]
            coeffs = entry.coeffs
            if coeffs.shape != values.shape:
                coeffs = broadcast_to(coeffs, values)
            average = broadcast_to(
                entry.coeffs.reshape(entry.coeffs.shape[0], -1).mean(1),
                values,
            )
            res = res.index_add(0, entry.cells, (average - coeffs) * values)
        return res


def _move_coupling(
    source: Float[Tensor, " C *s"],
    destination: Int[Tensor, " F"],
    face_mask: Bool[Tensor, " F"],
    coeff: Float[Tensor, " F"],
    value: Float[Tensor, " F *s"],
) -> None:
    """Move ``coeff * value`` from the left-hand side onto ``source``."""
    if not bool(face_mask.any()):
        return
    face_value = value[face_mask]
    face_coeff = coeff[face_mask]
    addition = broadcast_to(face_coeff, face_value) * face_value
    source.index_add_(0, destination[face_mask], -addition)


def _clear_fixed(
    entries: tuple[InternalCoeffs, ...], fixed: Bool[Tensor, " C"]
) -> tuple[InternalCoeffs, ...]:
    """Drop boundary diagonals that multiply a prescribed cell."""
    cleared: list[InternalCoeffs] = []
    for entry in entries:
        keep = ~fixed[entry.cells]
        mask = keep.reshape((-1,) + (1,) * (entry.coeffs.dim() - 1))
        cleared.append(
            InternalCoeffs(entry.cells, torch.where(mask, entry.coeffs, 0))
        )
    return tuple(cleared)


def _combine_internal(
    left: tuple[InternalCoeffs, ...],
    right: tuple[InternalCoeffs, ...],
    sign: int,
) -> tuple[InternalCoeffs, ...]:
    if not right:
        return left
    if not left:
        if sign == 1:
            return right
        return tuple(
            InternalCoeffs(entry.cells, sign * entry.coeffs) for entry in right
        )
    if len(left) != len(right):
        raise ValueError("internal_coeffs boundary sides do not match")
    combined: list[InternalCoeffs] = []
    for x, y in zip(left, right, strict=True):
        if x.cells.shape != y.cells.shape or not torch.equal(x.cells, y.cells):
            raise ValueError("internal_coeffs cells do not match")
        combined.append(InternalCoeffs(x.cells, x.coeffs + sign * y.coeffs))
    return tuple(combined)


def _combine(
    a: Float[Tensor, " Fs *s"] | None,
    b: Float[Tensor, " Fs *s"] | None,
    sign: int,
) -> Float[Tensor, " Fs *s"] | None:
    if b is None:
        return a
    if a is None:
        return sign * b
    return a + sign * b
