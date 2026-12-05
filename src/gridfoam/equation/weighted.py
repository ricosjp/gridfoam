"""Weighted assembly and solve of one finite-volume equation.

An :class:`~gridfoam.equation.interfaces.IEquation` only corrects its
unknown and assembles named term matrices. :class:`WeightedEquation`
holds one and the term weights, and performs the part every equation
shares: weight and sum the terms, relax, impose fixed cells and solve.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import final

from jaxtyping import Float, Int
from torch import Tensor

from gridfoam.core.fields.cell import CellField
from gridfoam.equation.context import SolvePass, TimeLevel
from gridfoam.equation.interfaces import IEquation
from gridfoam.equation.result import EquationResult
from gridfoam.equation.solve import solve_relaxed, weighted_sum
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.term_names import OperatorWeights, TermName

_DEFAULT_PASS = SolvePass()
_STEADY = TimeLevel()

type FixedCells = tuple[Int[Tensor, " K"], Float[Tensor, " K *s"]]


@final
class WeightedEquation:
    """Weight, relax and solve the terms of one equation.

    Parameters
    ----------
    equation : IEquation
        Boundary update and term matrices of the unknown.
    operators : mapping of (equation name, term) to Tensor, optional
        Weights for ``equation.name``. Unbound terms keep weight one.
    fixed : tuple of Tensor, optional
        Cell indices and values imposed after relaxation, in addition to
        the boundary's own fixed cells, such as wall-function cells.
    finish : callable, optional
        Applied to the solved field, such as a bound followed by a
        boundary update. ``equation.correct`` when omitted.
    """

    def __init__(
        self,
        equation: IEquation,
        operators: OperatorWeights | None = None,
        *,
        fixed: FixedCells | None = None,
        finish: Callable[[CellField], CellField] | None = None,
    ) -> None:
        self.equation = equation
        self.operators: OperatorWeights = {} if operators is None else operators
        self.fixed = fixed
        self.finish = equation.correct if finish is None else finish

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
        equation = self.equation
        field = equation.correct(field)
        terms = _assemble(equation, field, time)
        return weighted_sum(equation.name, terms, self.operators)

    def solve(
        self,
        field: CellField,
        solution: ISolverProvider,
        solve_pass: SolvePass = _DEFAULT_PASS,
        time: TimeLevel = _STEADY,
    ) -> EquationResult:
        """Assemble, weight, relax and solve the equation.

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

        Returns
        -------
        EquationResult
            Finished field, linear-solve report and unweighted terms.
        """
        equation = self.equation
        field = equation.correct(field)
        terms = _assemble(equation, field, time)
        solved, performance = solve_relaxed(
            weighted_sum(equation.name, terms, self.operators),
            field,
            solution,
            solve_pass,
            fixed=self.fixed,
        )
        return EquationResult(self.finish(solved), performance, terms)


def _assemble(
    equation: IEquation, field: CellField, time: TimeLevel
) -> Mapping[TermName, FvMatrix]:
    """Assemble ``equation`` with the time inputs of ``field``."""
    return equation.assemble(
        field,
        dt=time.dt,
        r_delta_t=time.r_delta_t,
        memory=time.memory(field.name),
    )
