"""Contract for one finite-volume equation.

An equation corrects its unknown and assembles named, unweighted term
matrices. :class:`~gridfoam.equation.weighted.WeightedEquation` weights,
relaxes and solves them, so an implementation provides only these three
members.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping

from gridfoam.core.fields.cell import CellField
from gridfoam.equation.context import TimeLevel
from gridfoam.fv.matrix import FvMatrix
from gridfoam.meta.term_names import EquationKey, TermName

_STEADY = TimeLevel()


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
        self, field: CellField, time: TimeLevel = _STEADY
    ) -> Mapping[TermName, FvMatrix]:
        """Return unweighted matrices with signs as written in the equation.

        ``field`` must have corrected boundary coefficients. Term keys
        select this equation's operator weights. Each matrix stores a
        volume-integrated contribution. A steady ``time`` (``dt=None``)
        gives a zero transient term.

        Parameters
        ----------
        field : CellField
            Unknown with corrected boundary coefficients.
        time : TimeLevel, optional
            Step width, local time steps and histories, applied with
            :meth:`TimeLevel.ddt`. The default is steady.

        Returns
        -------
        mapping of TermName to FvMatrix
            Unweighted, volume-integrated term matrices.
        """
        ...
