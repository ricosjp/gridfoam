"""Matrix weighting and linear solves for finite-volume equations.

:class:`~gridfoam.equation.weighted.WeightedEquation` uses these on the
terms an :class:`~gridfoam.equation.interfaces.IEquation` assembles.
Input and binding validation belongs to case preparation, not repeated
matrix addition.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

from jaxtyping import Float, Int
from torch import Tensor

from gridfoam.core.fields.cell import CellField
from gridfoam.equation.context import SolvePass
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.linalg.performance import SolverPerformance
from gridfoam.linalg.solve import solve
from gridfoam.meta.term_names import (
    EquationKey,
    OperatorWeights,
    TermName,
)

logger = logging.getLogger(__name__)


def find_relaxation_factor(
    table: Mapping[str, float], name: str | None, *, final: bool
) -> float | None:
    """Look up ``name`` or ``nameFinal`` in a relaxation table.

    Parameters
    ----------
    table : mapping of str to float
        Relaxation factors keyed by field or equation name.
    name : str or None
        Entry name, or ``field`` when this is ``None``.
    final : bool
        Look up ``nameFinal`` instead of ``name``.

    Returns
    -------
    float or None
        The stored factor, or ``None`` when that key is absent.
    """
    key = name or "field"
    if final:
        return table.get(f"{key}Final")
    if key in table:
        return table[key]
    return None


def weighted_sum(
    equation_name: EquationKey,
    terms: Mapping[TermName, FvMatrix],
    operators: OperatorWeights,
) -> FvMatrix:
    """Sum named matrices after applying ``operators``.

    Parameters
    ----------
    equation_name : EquationKey
        Explicit equation identity, independent of the unknown field name.
    terms : mapping of TermName to FvMatrix
        Matrices in assembly order.
    operators : mapping of (equation_name, term) to Tensor
        Weights validated at case setup. Unbound terms keep weight one.

    Returns
    -------
    FvMatrix
        The summed operator.
    """
    if not terms:
        raise ValueError(f"equation {equation_name} has no terms")
    total: FvMatrix | None = None
    for term, matrix in terms.items():
        weight = operators.get((equation_name, term))
        scaled = matrix if weight is None else weight * matrix
        total = scaled if total is None else total + scaled
    assert total is not None
    return total


def solve_relaxed(
    matrix: FvMatrix,
    field: CellField,
    solution: ISolverProvider,
    solve_pass: SolvePass,
    *,
    fixed: tuple[Int[Tensor, " K"], Float[Tensor, " K *s"]] | None = None,
) -> tuple[CellField, SolverPerformance]:
    """Relax, impose fixed cells and solve by the unknown's field name.

    Boundary coefficients must be evaluated before assembly. Cell constraints
    are applied after weighting and relaxation; the caller refreshes boundary
    values after the solve.

    Parameters
    ----------
    matrix : FvMatrix
        Assembled equation.
    field : CellField
        Unknown. Its name selects the solver and relaxation.
    solution : ISolverProvider
        Solver and relaxation lookup.
    solve_pass : SolvePass
        ``Final`` entries and the differentiation of the solve.
    fixed : tuple of Tensor, optional
        Further cell indices and values imposed after the boundary's own
        fixed cells, such as wall-function cells.

    Returns
    -------
    field : CellField
        Solved cell values. Boundary evaluation is invalidated.
    performance : SolverPerformance
        The linear solve.
    """
    final = solve_pass.final
    factor = find_relaxation_factor(
        solution.relaxation_factors.equations, field.name, final=final
    )
    if factor is not None:
        matrix = matrix.relaxed(factor, field.data)
    boundary = field.boundary
    if boundary is not None and boundary.values is not None:
        matrix = matrix.with_fixed_values(
            boundary.values.fixed_cells, boundary.values.fixed_values
        )
    if fixed is not None:
        matrix = matrix.with_fixed_values(*fixed)
    name = field.name or "field"
    config = solution.solver(name, final=final)
    logger.info("Solving for %s", name)
    try:
        values, performance = solve(
            matrix, config, field.data, grad_mode=solve_pass.grad_mode
        )
    except Exception as exc:
        exc.add_note(f"while solving {name}")
        raise
    performance.log(name)
    return field.with_data(values), performance
