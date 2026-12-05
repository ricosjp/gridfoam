"""Contract for one finite-volume equation.

An equation corrects its unknown and assembles named, unweighted term
matrices. :class:`~gridfoam.equation.weighted.WeightedEquation` weights,
relaxes and solves them, so an implementation provides only these three
members.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING

from torch import Tensor

from gridfoam.core.fields.cell import CellField
from gridfoam.fv.matrix import FvMatrix
from gridfoam.meta.term_names import EquationKey, TermName

if TYPE_CHECKING:
    from gridfoam.fv.operators.ddt import CrankNicolsonMemory


class IEquation(ABC):
    """Boundary update and term matrices of one finite-volume unknown."""

    @property
    @abstractmethod
    def name(self) -> EquationKey:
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
