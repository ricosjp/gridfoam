"""Non-orthogonal Poisson solver shared by potential flow and pressure.

potentialFoam and the pressure equation of SIMPLE / PISO / PIMPLE assemble
``fvm::laplacian(gamma, psi) == rhs`` once per iteration, pin a reference
cell when the field has no fixed value, solve the Poisson problem, and on
the last non-orthogonal iteration subtract the diffusive flux from
``phi``.  Named ``solve_poisson`` so it is not confused
with the discrete ``fvm.laplacian`` operator in ``gridfoam.fv``.
``n_non_orthogonal`` is OpenFOAM ``nNonOrthogonalCorrectors``.
"""

from __future__ import annotations

from dataclasses import dataclass

from jaxtyping import Float
from torch import Tensor

from gridfoam.boundary.conditions.interfaces import BoundaryInputs
from gridfoam.boundary.correct import Substitutes, correct_coupled_boundary
from gridfoam.core.fields import (
    BoundaryEvaluation,
    CellField,
    FaceField,
    require_boundary,
)
from gridfoam.equation.solve import solve_field
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.div import gauss_div
from gridfoam.fv.operators.laplacian import boundary_flux
from gridfoam.linalg.interfaces import ILinearSolver
from gridfoam.linalg.performance import SolverPerformance
from gridfoam.meta.config import SolverConfig
from gridfoam.meta.enums import SolverGradMode
from gridfoam.utils.broadcast import broadcast_to
from gridfoam.utils.dimensions import assert_compatible
from gridfoam.utils.safe import safe_positive_reciprocal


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


def balance_fixed_flux(
    phi: FaceField,
    boundary: BoundaryEvaluation,
    *,
    target_divergence: Float[Tensor, " C"] | None = None,
) -> FaceField:
    """Recover fluxes on immersed faces whose Dirichlet rows were replaced.

    The closest face fixes the cell value. All snapped faces of that cell
    share the missing outward flux in proportion to their areas.

    Parameters
    ----------
    phi : FaceField
        Scalar flux reconstructed with the original matrix.
    boundary : BoundaryEvaluation
        Boundary data used to constrain the solve.
    target_divergence : Tensor, optional
        Zero for a projected flow. For a diffusive flux, the Poisson RHS.

    Returns
    -------
    FaceField
        Flux adjusted only on the snapped faces of constrained cells.
    """
    if not boundary.fixed_faces:
        return phi
    grid = phi.grid
    imbalance = gauss_div(grid, phi)
    if target_divergence is not None:
        imbalance = imbalance - target_divergence
    imbalance = grid.cell_volumes * imbalance

    total_area = grid.cell_volumes.new_zeros(grid.num_cells)
    for patch, selected in boundary.fixed_faces:
        total_area = total_area.index_add(
            0, patch.adj_cells[selected], patch.mag_Sf[selected]
        )
    for patch, selected in boundary.fixed_faces:
        cells = patch.adj_cells[selected]
        weight = patch.mag_Sf[selected] * safe_positive_reciprocal(
            total_area[cells]
        )
        idx = patch.idx[selected]
        values = phi.boundary_side(patch.kind, patch.side)[idx]
        phi = phi.scatter_boundary_side(
            patch.kind, patch.side, idx, values - weight * imbalance[cells]
        )
    return phi


def solve_poisson(
    unknown: CellField,
    scheme: IDiscretization,
    solver: SolverConfig | ILinearSolver,
    *,
    n_non_orthogonal: int,
    gamma: CellField | float = 1.0,
    rhs: Float[Tensor, " C *s"] | None = None,
    reference: tuple[int, float] | None = None,
    phi: FaceField | None = None,
    boundary_inputs: BoundaryInputs | None = None,
    substitutes: Substitutes | None = None,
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
        Linear solver for every non-orthogonal correction.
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
        ``gamma |Sf| snGrad``, with snapped faces recovered from the RHS.
    boundary_inputs : BoundaryInputs, optional
        Fields and fluxes read by coupled patch conditions when the
        boundary is evaluated, before assembly and after the last solve.
        Omitted, only local conditions can be evaluated.
    substitutes : Substitutes, optional
        Local conditions evaluated in place of coupled condition types
        whose inputs are not available yet.
    grad_mode : SolverGradMode, optional
        ``adjoint`` differentiates with one transposed solve.
        ``unrolled`` records a Krylov iteration.

    Returns
    -------
    PoissonSolution
        Solved field, updated flux and one performance per iteration.
    """
    _validate_corrections(n_non_orthogonal, phi)
    current = unknown
    updated = phi
    records: list[SolverPerformance] = []
    last = n_non_orthogonal
    # One solve plus nNonOrthogonalCorrectors rebuilds of the explicit
    # correction. The flux is reduced only on the last pass.
    for correction in range(last + 1):
        # Boundary coefficients depend on the latest cell values.
        current = correct_coupled_boundary(
            current, boundary_inputs, substitutes=substitutes
        )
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
        label = current.name or "psi"
        if last:
            label = f"{label}, corrector {correction + 1}"
        solution, performance = solve_field(
            solve_matrix, solver, current.data, label=label, grad_mode=grad_mode
        )
        records.append(performance)
        if updated is not None and correction == last:
            diffused = boundary_flux(current, gamma, solution).with_single(
                matrix.flux(solution)
            )
            assert_compatible(
                updated.dimension, diffused.dimension, "Poisson flux correction"
            )
            diffused = balance_fixed_flux(
                diffused, boundary, target_divergence=rhs
            )
            updated = (updated - diffused).with_time_history(updated)
        current = current.with_data(solution)
    return PoissonSolution(
        correct_coupled_boundary(
            current, boundary_inputs, substitutes=substitutes
        ),
        updated,
        tuple(records),
    )


def _validate_corrections(n_non_orthogonal: int, phi: FaceField | None) -> None:
    if n_non_orthogonal < 0:
        raise ValueError("nNonOrthogonalCorrectors must be >= 0")
    if phi is not None and phi.component_shape != ():
        raise ValueError("the flux subtracted on the last iteration is scalar")
