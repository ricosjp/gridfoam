"""Contract for one finite-volume equation.

An equation assembles named, unweighted matrices and solves their weighted
sum. Each concrete equation implements this contract itself.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING

from torch import Tensor

from gridfoam.core.fields.cell import CellField
from gridfoam.equation.result import EquationResult
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.enums import EquationName, SolverGradMode
from gridfoam.meta.term_names import TermName

if TYPE_CHECKING:
    from gridfoam.fv.operators.ddt import CrankNicolsonMemory


class IEquation(ABC):
    """Assemble and solve one finite-volume unknown."""

    @property
    @abstractmethod
    def name(self) -> EquationName:
        """Identity used to select this equation's operator weights."""
        ...

    @abstractmethod
    def correct(self, field: CellField) -> CellField:
        """Refresh boundary values before assembly and after the solve.

        Parameters
        ----------
        field : CellField
            Unknown whose boundary values are refreshed.

        Returns
        -------
        CellField
            Field with refreshed boundary values.
        """
        ...

    @abstractmethod
    def assemble(
        self,
        field: CellField,
        *,
        dt: float | None = None,
        r_delta_t: Tensor | CellField | None = None,
        memory: CrankNicolsonMemory | None = None,
    ) -> Mapping[TermName, FvMatrix]:
        """Return unweighted matrices with signs as written in the equation.

        ``field`` must have corrected boundary coefficients. Term keys
        select this equation's operator weights. Each matrix stores a
        volume-integrated contribution. ``dt=None`` omits transient terms.

        Parameters
        ----------
        field : CellField
            Unknown with corrected boundary coefficients.
        dt : float, optional
            Current time-step width, or ``None`` to omit transient terms.
        r_delta_t : Tensor or CellField, optional
            Cell-wise inverse time steps for ``localEuler``.
        memory : CrankNicolsonMemory, optional
            Persistent derivative history for this equation.

        Returns
        -------
        mapping of TermName to FvMatrix
            Unweighted, volume-integrated term matrices.
        """
        ...

    @abstractmethod
    def matrix(
        self,
        field: CellField,
        *,
        dt: float | None = None,
        r_delta_t: Tensor | CellField | None = None,
        memory: CrankNicolsonMemory | None = None,
    ) -> FvMatrix:
        """Assemble a boundary-corrected field and apply term weights.

        Parameters
        ----------
        field : CellField
            Unknown corrected before the weighted assembly.
        dt : float, optional
            Current time-step width, or ``None`` to omit the time
            derivative.
        r_delta_t : Tensor or CellField, optional
            Cell-wise inverse time steps for ``localEuler``.
        memory : CrankNicolsonMemory, optional
            Persistent derivative history for this equation.

        Returns
        -------
        FvMatrix
            Weighted matrix of the boundary-corrected field.
        """
        ...

    @abstractmethod
    def solve(
        self,
        field: CellField,
        solution: ISolverProvider,
        *,
        dt: float | None = None,
        final: bool = False,
        r_delta_t: Tensor | CellField | None = None,
        memory: CrankNicolsonMemory | None = None,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    ) -> EquationResult:
        """Assemble, weight, relax and solve one equation.

        Parameters
        ----------
        field : CellField
            Initial unknown. Boundary conditions are evaluated before
            assembly and again on the solved field.
        solution : ISolverProvider
            Solver and relaxation settings selected by ``field.name``.
        dt : float, optional
            Current time-step width. ``None`` omits the time derivative.
        final : bool, optional
            Select ``Final`` solver and relaxation entries.
        r_delta_t : Tensor or CellField, optional
            Cell-wise inverse time steps for ``localEuler``.
        memory : CrankNicolsonMemory, optional
            Persistent derivative history for this equation.
        grad_mode : SolverGradMode, optional
            ``adjoint`` differentiates with one transposed solve.
            ``unrolled`` records a Krylov iteration.

        Returns
        -------
        EquationResult
            Solved field, linear-solve report and unweighted term matrices.
        """
        ...
