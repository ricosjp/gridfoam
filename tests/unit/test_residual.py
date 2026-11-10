"""Algebraic residuals use ``L1`` magnitude and a strict convergence test."""

from __future__ import annotations

import torch

from gridfoam.boundary.conditions.basic import EmptyBC, ZeroGradientBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv import laplacian
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.performance import (
    converged,
    magnitude,
    normalised_residual,
)
from gridfoam.meta.config.fvsolution import KrylovSolverConfig
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import (
    LaplacianScheme,
    NormType,
    PreconditionerType,
    SolverType,
)
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless


def _zero_field(grid: AxisProjectedGrid) -> CellField:
    """Corrected zero scalar with zero gradient on patches that have area.

    Parameters
    ----------
    grid : AxisProjectedGrid
        Grid that owns the cells.

    Returns
    -------
    CellField
        Zero field after ``correct_boundary``.
    """
    conditions: dict[PatchName, ZeroGradientBC | EmptyBC] = {}
    for name, blocks in grid.patches.items():
        if all(block.Sf.abs().sum().item() == 0.0 for block in blocks):
            conditions[name] = EmptyBC()
        else:
            conditions[name] = ZeroGradientBC()
    field = CellField.zeros(grid, dimless, name=field_name("p"))
    return correct_boundary(field.with_boundary_conditions(conditions))


def test_zero_field_has_zero_algebraic_residual(
    small_axis_projected_grid: AxisProjectedGrid,
) -> None:
    """A zero unknown and a zero source have a zero matrix product.

    The same is true of a zero field on a zero-gradient Laplacian.
    """
    grid = small_axis_projected_grid
    matrix = FvMatrix.zeros(grid, ())
    unknown = torch.zeros(
        grid.num_cells,
        dtype=grid.dtype,
        device=grid.device,
    )
    assert torch.equal(matrix.multiply(unknown), unknown)
    assert magnitude(matrix.residual(unknown), NormType.L_1) == 0.0

    field = _zero_field(grid)
    laplacian_matrix = laplacian(
        1.0,
        field,
        LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL,
    )
    product = laplacian_matrix.multiply(field.data)
    assert torch.equal(product, laplacian_matrix.source)
    assert magnitude(laplacian_matrix.residual(field.data), NormType.L_1) == (
        0.0
    )


def test_magnitude_and_normalised_residual_use_the_requested_norm() -> None:
    """``L1`` magnitude is the sum of absolute values, then divided."""
    field = torch.tensor([1.0, -2.0, 3.0])
    assert magnitude(field, NormType.L_1) == 6.0
    assert normalised_residual(field, 2.0, NormType.L_1) == 3.0
    config = KrylovSolverConfig(
        solver=SolverType.PCG,
        preconditioner=PreconditionerType.DIAGONAL,
    )
    assert config.norm_type is NormType.L_1


def test_converged_is_strict_and_accepts_either_tolerance() -> None:
    """Either absolute or relative tolerance suffices, and equality does not.

    The relative test is ``final < rel_tol * initial``.
    """
    assert converged(1e-9, 1.0, 1e-6, 0.0)
    assert not converged(1e-6, 1.0, 1e-6, 0.0)
    assert not converged(1e-3, 1.0, 1e-6, 0.0)
    # Absolute miss, relative hit.
    assert converged(5e-5, 1e-3, 1e-6, 0.1)
    # Absolute hit, relative miss.
    assert converged(1e-7, 1e-8, 1e-6, 0.1)
    assert not converged(2e-4, 1e-3, 1e-6, 0.1)


def test_residual_is_positive_for_a_mismatch(
    small_axis_projected_grid: AxisProjectedGrid,
) -> None:
    """A field that does not satisfy ``A x = b`` has a positive residual."""
    grid = small_axis_projected_grid
    matrix = FvMatrix.zeros(grid, ())
    matrix.diag.fill_(2.0)
    matrix.source.fill_(1.0)
    unknown = torch.ones(
        grid.num_cells,
        dtype=grid.dtype,
        device=grid.device,
    )
    assert magnitude(matrix.residual(unknown), NormType.L_1) > 0.0
