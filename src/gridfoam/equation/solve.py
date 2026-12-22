"""Matrix weighting, linear solves and bounding for finite-volume equations.

:class:`~gridfoam.equation.weighted.WeightedEquation` uses these on the
terms an :class:`~gridfoam.equation.interfaces.IEquation` assembles and on
the solved unknown.
Input and binding validation belongs to case preparation, not repeated
matrix addition.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

import torch
from jaxtyping import Float, Int
from torch import Tensor

from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.equation.context import SolvePass
from gridfoam.fv.interpolate.weights import linear_face_values
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.interfaces import ILinearSolver, ISolverProvider
from gridfoam.linalg.performance import SolverPerformance
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import SolverConfig
from gridfoam.meta.enums import SolverGradMode
from gridfoam.meta.term_names import (
    EquationKey,
    OperatorWeights,
    TermName,
)
from gridfoam.utils.safe import small_like

logger = logging.getLogger(__name__)

type FixedCells = tuple[Int[Tensor, " K"], Float[Tensor, " K *s"]]
"""Cell indices and values imposed on a matrix after relaxation."""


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


def solve_field(
    matrix: FvMatrix,
    solver: SolverConfig | ILinearSolver,
    psi: Float[Tensor, " C *s"],
    *,
    label: str,
    grad_mode: SolverGradMode,
) -> tuple[Float[Tensor, " C *s"], SolverPerformance]:
    """Solve an assembled system with the same label in logs and errors.

    Parameters
    ----------
    matrix : FvMatrix
        System with any relaxation and constraints already applied.
    solver : SolverConfig or ILinearSolver
        Solver selected for this pass.
    psi : Tensor
        Current field values used as the initial guess.
    label : str
        Field name, optionally including the corrector number.
    grad_mode : SolverGradMode
        Differentiation mode for the linear solve.

    Returns
    -------
    values : Tensor
        Solved field values.
    performance : SolverPerformance
        Per-component residuals and iteration counts.
    """
    logger.info("Solving for %s", label)
    try:
        values, performance = solve(matrix, solver, psi, grad_mode=grad_mode)
    except Exception as exc:
        exc.add_note(f"while solving {label}")
        raise
    performance.log(label)
    return values, performance


def solve_relaxed(
    matrix: FvMatrix,
    field: CellField,
    solution: ISolverProvider,
    solve_pass: SolvePass,
    *,
    fixed: FixedCells | None = None,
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
    fixed : FixedCells, optional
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
    values, performance = solve_field(
        matrix,
        solution.solver(name, final=final),
        field.data,
        label=name,
        grad_mode=solve_pass.grad_mode,
    )
    return field.with_data(values), performance


def bound(field: CellField, floor: float) -> CellField:
    """Bound the internal values from below, as OpenFOAM ``bound``.

    A nonpositive cell takes the face average of the clamped field around
    it rather than the floor itself, so one undershoot does not turn into
    a near-zero value. Boundary values are not refreshed.

    Parameters
    ----------
    field : CellField
        Scalar field bounded from below in the internal cells.
    floor : float
        Lower limit, raised to a tiny positive value when positive.

    Returns
    -------
    CellField
        Field with bounded internal values; its boundary evaluation is
        invalidated.
    """
    limit = field.data.new_tensor(floor)
    if floor > 0.0:
        limit = torch.maximum(limit, small_like(field.data))
    clamped = torch.clamp(field.data, min=limit)
    average = torch.maximum(_face_average(field.grid, clamped), limit)
    return field.with_data(torch.where(field.data > 0, clamped, average))


def _face_average(grid: IGrid, values: Float[Tensor, " C"]) -> Tensor:
    """Area-weighted mean of linearly interpolated internal-face values.

    A cell without internal faces keeps its own value.
    """
    internal = grid.internal
    owner, neighbour = internal.owner_s, internal.neighbour_s
    face = linear_face_values(grid, values)
    area = internal.mag_Sf_s
    total = torch.zeros_like(values)
    total = total.index_add(0, owner, area * face)
    total = total.index_add(0, neighbour, area * face)
    measure = torch.zeros_like(values)
    measure = measure.index_add(0, owner, area)
    measure = measure.index_add(0, neighbour, area)
    has_faces = measure > 0
    safe = torch.where(has_faces, measure, torch.ones_like(measure))
    return torch.where(has_faces, total / safe, values)
