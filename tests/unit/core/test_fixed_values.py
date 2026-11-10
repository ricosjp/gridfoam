"""``set_values`` keeps the prescribed value through a symmetric solve."""

from __future__ import annotations

import pytest
import torch

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.solve import solve
from gridfoam.meta.config.fvsolution import KrylovSolverConfig
from gridfoam.meta.enums import PreconditionerType, SolverType


@pytest.mark.parametrize("shape", [(), (3,), (3, 3)])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_fixed_values_match_dense_system_and_gradients(
    small_axis_projected_grid: AxisProjectedGrid,
    shape: tuple[int, ...],
    sign: float,
) -> None:
    """Fixed cells keep their value and match a reduced dense solve.

    The gradient of the squared solution with respect to those values
    matches the dense system.
    """
    grid = small_axis_projected_grid
    matrix = FvMatrix.zeros(grid, shape)
    matrix.diag.fill_(10.0 * sign)
    matrix.upper.fill_(-sign)
    matrix.lower.copy_(matrix.upper)
    generator = torch.Generator().manual_seed(3)
    matrix.source.copy_(
        torch.randn(
            matrix.source.shape,
            dtype=grid.dtype,
            generator=generator,
        )
    )
    source_before = matrix.source.clone()
    cells = torch.tensor(
        [0, 1, grid.num_cells - 1],
        device=grid.device,
    )
    values = torch.randn(
        (cells.numel(), *shape),
        dtype=grid.dtype,
        device=grid.device,
        generator=generator,
        requires_grad=True,
    )
    constrained = matrix.set_values(cells, values)
    torch.testing.assert_close(constrained.upper, constrained.lower)
    torch.testing.assert_close(matrix.source, source_before)

    config = KrylovSolverConfig(
        solver=SolverType.PCG,
        preconditioner=PreconditionerType.DIAGONAL,
        tolerance=1e-12,
        relTol=0,
        maxIter=500,
    )
    solution, performance = solve(constrained, config)
    assert performance.converged
    torch.testing.assert_close(
        solution[cells],
        values,
        atol=1e-12,
        rtol=0,
    )

    # Reduced dense system: the fixed unknowns stay at ``values``.
    dense = torch.diag(matrix.diag)
    dense.index_put_(
        (grid.owner, grid.neighbour),
        matrix.upper,
        accumulate=True,
    )
    dense.index_put_(
        (grid.neighbour, grid.owner),
        matrix.lower,
        accumulate=True,
    )
    free = torch.ones(grid.num_cells, dtype=torch.bool, device=grid.device)
    free[cells] = False
    flat_values = values.reshape(cells.numel(), -1)
    rhs = (
        matrix.source.reshape(grid.num_cells, -1)[free]
        - dense[free][:, cells] @ flat_values
    )
    free_solution = torch.linalg.solve(dense[free][:, free], rhs)
    expected = torch.zeros_like(matrix.source).reshape(grid.num_cells, -1)
    expected[free] = free_solution
    expected = expected.index_copy(0, cells, flat_values).reshape_as(
        matrix.source
    )
    torch.testing.assert_close(solution, expected, atol=1e-11, rtol=0)
    actual_gradient = torch.autograd.grad(solution.square().sum(), values)[0]
    expected_gradient = torch.autograd.grad(expected.square().sum(), values)[0]
    torch.testing.assert_close(
        actual_gradient,
        expected_gradient,
        atol=1e-10,
        rtol=0,
    )
