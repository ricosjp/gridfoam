"""Solved unknown, linear-solve record and named term matrices."""

from collections.abc import Mapping
from dataclasses import dataclass

from gridfoam.core.fields.cell import CellField
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.performance import SolverPerformance
from gridfoam.meta.term_names import TermName


@dataclass(frozen=True)
class EquationResult:
    """Unknown and linear-solve record from one equation.

    Attributes
    ----------
    field : CellField
        Updated unknown, with its boundary corrected.
    performance : SolverPerformance
        The linear solve.
    terms : Mapping[TermName, FvMatrix]
        Named matrices before they were weighted and summed.
    """

    field: CellField
    performance: SolverPerformance
    terms: Mapping[TermName, FvMatrix]
