"""Non-orthogonal Poisson solver shared by potential flow and pressure.

potentialFoam and the pressure equation of SIMPLE / PISO / PIMPLE assemble
``fvm::laplacian(gamma, psi) == rhs`` once per iteration, pin a reference
cell when the field has no fixed value, solve the Poisson problem, and on
the last non-orthogonal iteration subtract ``fvMatrix::flux`` from the
internal faces of ``phi``.  Named ``solve_poisson`` so it is not confused
with the discrete ``fvm.laplacian`` operator in ``gridfoam.fv``.
``n_non_orthogonal`` is OpenFOAM ``nNonOrthogonalCorrectors``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace

from jaxtyping import Float
from torch import Tensor

from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField, FaceField, require_boundary
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.laplacian import boundary_flux
from gridfoam.linalg.interfaces import ILinearSolver
from gridfoam.linalg.performance import SolverPerformance
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import SolverConfig
from gridfoam.meta.enums import SolverGradMode
from gridfoam.utils.broadcast import broadcast_to
from gridfoam.utils.dimensions import assert_compatible

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PoissonSolution:
    """Field and optional flux after the non-orthogonal loop.

    Attributes
    ----------
    field : CellField
        Solved unknown with a corrected boundary.
    phi : FaceField or None
        Incoming flux reduced by ``fvMatrix::flux`` on the last iteration,
        including the boundary blocks.  ``None`` when the caller did not
        pass a flux.
    performances : tuple of SolverPerformance
        One record per iteration, in order.
    """

    field: CellField
    phi: FaceField | None
    performances: tuple[SolverPerformance, ...]


def solve_poisson(
    unknown: CellField,
    scheme: IDiscretization,
    solver: SolverConfig | ILinearSolver,
    final_solver: SolverConfig | ILinearSolver | None = None,
    *,
    n_non_orthogonal: int,
    gamma: CellField | float = 1.0,
    rhs: Float[Tensor, " C *s"] | None = None,
    reference: tuple[int, float] | None = None,
    phi: FaceField | None = None,
    correct_boundaries: Callable[[CellField], CellField] = correct_boundary,
    grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
) -> PoissonSolution:
    """Solve the Poisson equation ``fvm::laplacian(gamma, psi) == rhs``.

    Parameters
    ----------
    unknown : CellField
        Initial field.  Its name selects ``laplacianSchemes``.  The
        boundary is corrected at the start of every iteration.
    scheme : IDiscretization
        ``fvSchemes`` lookup.
    solver : SolverConfig or ILinearSolver
        Linear solver used before the final non-orthogonal correction.
    final_solver : SolverConfig or ILinearSolver, optional
        Solver for the last correction, such as ``pFinal``. Defaults to
        ``solver`` when omitted.
    n_non_orthogonal : int
        Extra iterations after the first solve.  Zero is one solve.
    gamma : CellField or float, optional
        Diffusivity.  A number selects ``laplacian(<unknown>)``.
    rhs : Tensor, optional
        Explicit cell field on the right-hand side.  It is multiplied by
        the cell volume, as in ``fvMatrix::operator==``.  Held fixed for
        every iteration.
    reference : tuple of int and float, optional
        ``(cell, value)`` passed to ``setReference`` on every iteration.
    phi : FaceField, optional
        Flux updated on the last iteration by ``phi -= flux(psi)``.
        Internal faces use ``fvMatrix::flux``.  Boundary faces use
        ``gamma |Sf| snGrad``.
    correct_boundaries : callable, optional
        Evaluate the current field before assembly and after the last solve.
        The default evaluates local conditions only.
    grad_mode : SolverGradMode, optional
        ``adjoint`` differentiates with one transposed solve.
        ``unrolled`` records a Krylov iteration.

    Returns
    -------
    PoissonSolution
        Solved field, updated flux and one performance per iteration.
    """
    if n_non_orthogonal < 0:
        raise ValueError("nNonOrthogonalCorrectors must be >= 0")
    if phi is not None and phi.component_shape != ():
        raise ValueError("the flux subtracted on the last iteration is scalar")
    current = unknown
    updated = phi
    records: list[SolverPerformance] = []
    last = n_non_orthogonal
    # One solve plus nNonOrthogonalCorrectors rebuilds of the explicit
    # correction. The flux is reduced only on the last pass.
    for correction in range(last + 1):
        # Boundary coefficients depend on the latest cell values.
        current = correct_boundaries(current)
        matrix = scheme.fvm.laplacian(gamma, current)
        if rhs is not None:
            volume = broadcast_to(current.grid.cell_volumes, rhs)
            matrix = matrix.add_source(volume * rhs)
        boundary = require_boundary(current)
        solve_matrix = matrix.with_fixed_values(
            boundary.fixed_cells, boundary.fixed_values
        )
        if reference is not None:
            cell, value = reference
            solve_matrix = solve_matrix.with_reference(cell, value)
        chosen = final_solver if correction == last and final_solver else solver
        label = current.name or "psi"
        if last:
            label = f"{label}, corrector {correction + 1}"
        logger.info("Solving for %s", label)
        solution, performance = solve(
            solve_matrix, chosen, current.data, grad_mode=grad_mode
        )
        performance.log(label)
        records.append(performance)
        if updated is not None and correction == last:
            diffused = boundary_flux(current, gamma, solution)
            assert_compatible(
                updated.dimension, diffused.dimension, "Poisson flux correction"
            )
            updated = replace(
                updated,
                single=updated.single - matrix.flux(solution),
                domain=updated.domain - diffused.domain,
                immersed_owner=(
                    updated.immersed_owner - diffused.immersed_owner
                ),
                immersed_neighbour=(
                    updated.immersed_neighbour - diffused.immersed_neighbour
                ),
            )
        current = current.with_data(solution)
    return PoissonSolution(correct_boundaries(current), updated, tuple(records))
