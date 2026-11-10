"""Matrix arithmetic, source replacement, and under-relaxation."""

from __future__ import annotations

import pytest
import torch

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.matrix import FvMatrix


def test_fvmatrix_diagonal_obeys_add_sub_neg(
    small_axis_projected_grid: AxisProjectedGrid,
) -> None:
    """Addition, subtraction, and negation apply to the diagonal."""
    grid = small_axis_projected_grid
    left = FvMatrix.zeros(grid, ())
    right = FvMatrix.zeros(grid, ())
    generator = torch.Generator().manual_seed(0)
    for matrix in (left, right):
        matrix.diag.copy_(torch.randn(matrix.diag.shape, generator=generator))
        matrix.upper.copy_(torch.randn(matrix.upper.shape, generator=generator))
        matrix.lower.copy_(torch.randn(matrix.lower.shape, generator=generator))
        matrix.source.copy_(
            torch.randn(matrix.source.shape, generator=generator)
        )

    added = left + right
    assert torch.allclose(added.diag, left.diag + right.diag)
    subtracted = left - right
    assert torch.allclose(subtracted.diag, left.diag - right.diag)
    negated = -left
    assert torch.allclose(negated.diag, -left.diag)


def test_fvmatrix_A_and_H_operators(
    small_axis_projected_grid: AxisProjectedGrid,
) -> None:
    """``A`` is the diagonal over the cell volume; ``H`` matches ``x``."""
    grid = small_axis_projected_grid
    matrix = FvMatrix.zeros(grid, ())
    matrix.diag.fill_(3.0)
    matrix.source.fill_(1.0)
    unknown = torch.ones(
        (grid.num_cells,),
        dtype=grid.dtype,
        device=grid.device,
    )
    assert torch.allclose(matrix.A(), matrix.diag / grid.cell_volumes)
    explicit = matrix.H(unknown)
    assert explicit.shape == unknown.shape


@pytest.mark.parametrize("shape", [(), (3,), (3, 3)])
def test_add_source_keeps_the_base_source_independent(
    small_axis_projected_grid: AxisProjectedGrid,
    shape: tuple[int, ...],
) -> None:
    """Adding a source keeps gradients and does not rewrite the base source.

    ``A`` is unchanged. The change in ``H`` is the added source divided
    by the cell volume.
    """
    grid = small_axis_projected_grid
    base = FvMatrix.zeros(grid, shape)
    base.diag.fill_(2.0)
    base.upper.fill_(-0.2)
    base.lower.fill_(-0.3)
    source = torch.ones(
        base.source.shape,
        dtype=grid.dtype,
        device=grid.device,
        requires_grad=True,
    )
    base = base.with_source(source)
    force = torch.full_like(source, 0.5, requires_grad=True)
    predictor = base.add_source(force)

    unknown = torch.ones_like(base.source)
    volumes = grid.cell_volumes.reshape(grid.num_cells, *([1] * len(shape)))
    torch.testing.assert_close(predictor.A(), base.A())
    torch.testing.assert_close(
        predictor.H(unknown) - base.H(unknown),
        force / volumes,
    )
    source_grad, force_grad = torch.autograd.grad(
        predictor.source.sum(),
        (source, force),
    )
    torch.testing.assert_close(source_grad, torch.ones_like(source))
    torch.testing.assert_close(force_grad, torch.ones_like(force))

    before = source.detach().clone()
    with torch.no_grad():
        predictor.source.add_(1.0)
    torch.testing.assert_close(source, before)


def test_add_source_preserves_absent_face_correction(
    small_axis_projected_grid: AxisProjectedGrid,
) -> None:
    """Replacing or adding a source does not create a face-flux correction."""
    grid = small_axis_projected_grid
    base = FvMatrix.zeros(grid, ())
    assert base.with_source(base.source).face_flux_correction is None
    added = base.add_source(torch.zeros_like(base.source))
    assert added.face_flux_correction is None


def test_relaxed_leaves_the_original_matrix(
    small_axis_projected_grid: AxisProjectedGrid,
) -> None:
    """Under-relaxation returns a new matrix and leaves the original."""
    grid = small_axis_projected_grid
    base = FvMatrix.zeros(grid, ())
    base.diag.fill_(4.0)
    base.upper.fill_(-0.5)
    base.lower.fill_(-0.5)
    psi = torch.ones_like(base.source)
    assert base.relaxed(0.0, psi) is base

    diag_before = base.diag.clone()
    source_before = base.source.clone()
    relaxed = base.relaxed(0.5, psi)
    assert torch.equal(base.diag, diag_before)
    assert torch.equal(base.source, source_before)
    assert relaxed is not base
    assert torch.all(relaxed.diag > base.diag)
