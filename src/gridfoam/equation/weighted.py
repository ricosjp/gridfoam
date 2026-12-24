"""Weighted assembly and solve of one finite-volume equation.

An :class:`~gridfoam.equation.interfaces.IEquation` only corrects its
unknown and assembles named term matrices. :class:`WeightedEquation`
holds one and the term weights, and performs the part every equation
shares: weight and sum the terms, relax, impose fixed cells, solve and,
when asked, bound the solution from below.
"""

from __future__ import annotations

from typing import final

from gridfoam.core.fields.cell import CellField
from gridfoam.equation.context import SolvePass, TimeLevel
from gridfoam.equation.interfaces import IEquation
from gridfoam.equation.result import EquationResult
from gridfoam.equation.solve import (
    FixedCells,
    bound,
    solve_relaxed,
    weighted_sum,
)
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.term_names import OperatorWeights

_DEFAULT_PASS = SolvePass()
_STEADY = TimeLevel()


@final
class WeightedEquation:
    """Weight, relax and solve the terms of one equation.

    Parameters
    ----------
    equation : IEquation
        Boundary update and term matrices of the unknown.
    operators : mapping of (equation name, term) to Tensor, optional
        Weights for ``equation.name``. Unbound terms keep weight one.
    """

    def __init__(
        self,
        equation: IEquation,
        operators: OperatorWeights | None = None,
    ) -> None:
        self.equation = equation
        self.operators: OperatorWeights = {} if operators is None else operators

    def matrix(self, field: CellField, time: TimeLevel = _STEADY) -> FvMatrix:
        """Correct ``field``, assemble the terms and apply the weights.

        Parameters
        ----------
        field : CellField
            Unknown corrected before assembly.
        time : TimeLevel, optional
            Step width, local time steps and the history of
            ``field.name``. The default is steady.

        Returns
        -------
        FvMatrix
            Weighted sum of the term matrices.
        """
        return self.assemble(field, time)[1]

    def assemble(
        self, field: CellField, time: TimeLevel = _STEADY
    ) -> tuple[CellField, FvMatrix]:
        """Return the corrected unknown and the operator assembled from it.

        Parameters
        ----------
        field : CellField
            Unknown before boundary evaluation.
        time : TimeLevel, optional
            Time step and histories for transient terms.

        Returns
        -------
        CellField, FvMatrix
            Consistent boundary values and weighted, unrelaxed matrix.
        """
        equation = self.equation
        corrected = equation.correct(field)
        terms = equation.assemble(corrected, time)
        return corrected, weighted_sum(equation.name, terms, self.operators)

    def solve(
        self,
        field: CellField,
        solution: ISolverProvider,
        solve_pass: SolvePass = _DEFAULT_PASS,
        time: TimeLevel = _STEADY,
        *,
        fixed: FixedCells | None = None,
        floor: float | None = None,
    ) -> EquationResult:
        """Assemble, weight, relax and solve the equation.

        The order is: correct, assemble, weight, relax, impose the
        boundary's fixed cells and ``fixed``, solve, :func:`bound` at
        ``floor``, correct.

        Parameters
        ----------
        field : CellField
            Initial unknown. Its boundary is corrected before assembly.
        solution : ISolverProvider
            Solver and relaxation settings selected by ``field.name``.
        solve_pass : SolvePass, optional
            ``Final`` entries and the differentiation of the solve.
        time : TimeLevel, optional
            Step width, local time steps and the history of
            ``field.name``. The default is steady.
        fixed : FixedCells, optional
            Further cells imposed after relaxation, such as wall-function
            cells, including rows with a zero diagonal.
        floor : float, optional
            Lower bound of the solved internal values, as OpenFOAM
            ``bound``; ``None`` leaves the solution unbounded.

        Returns
        -------
        EquationResult
            Corrected solution, linear-solve report and unweighted terms.
        """
        equation = self.equation
        field = equation.correct(field)
        terms = equation.assemble(field, time)
        solved, performance = solve_relaxed(
            weighted_sum(equation.name, terms, self.operators),
            field,
            solution,
            solve_pass,
            fixed=fixed,
        )
        if floor is not None:
            solved = bound(solved, floor)
        return EquationResult(equation.correct(solved), performance, terms)
