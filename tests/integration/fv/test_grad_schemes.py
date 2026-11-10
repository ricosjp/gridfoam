"""Cell gradients of linear fields on small Cartesian meshes.

``Gauss linear`` recovers ``grad(x) = (1, 0, 0)`` in cells that do not
touch a domain boundary when the boundary value is the adjacent cell
value. ``leastSquares`` does the same, including on one refinement
level. A constant field with zero-gradient boundaries has zero gradient
on a uniform mesh. A nonsymmetric Jacobian fixes the component order
``(cell, component, derivative)``.
"""

from __future__ import annotations

import torch
from tests.helpers import (
    interior_mask,
    linear_scalar_field,
    make_grid,
    refined_grid,
)

from gridfoam.boundary.conditions.basic import NeumannBC, ZeroGradientBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.fv import grad
from gridfoam.meta.enums import GradScheme
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless


def test_gauss_linear_grad_of_x_on_interior_cells() -> None:
    """Interior ``Gauss linear`` gradient of ``x`` is ``(1, 0, 0)``."""
    grid = make_grid((4, 4, 1))
    field = linear_scalar_field(grid)
    interior = interior_mask(grid)
    assert int(interior.sum()) > 0

    gradient = grad(field, GradScheme.GAUSS_LINEAR)

    expected = torch.tensor(
        [1.0, 0.0, 0.0], dtype=grid.dtype, device=grid.device
    )
    torch.testing.assert_close(
        gradient[interior],
        expected.expand_as(gradient[interior]),
        atol=1e-12,
        rtol=1e-12,
    )


def test_least_squares_grad_of_x_on_interior_cells() -> None:
    """``leastSquares`` is linear-exact off the boundary, refined or not."""
    expected_row = (1.0, 0.0, 0.0)
    for grid in (make_grid((4, 4, 1)), refined_grid()):
        field = linear_scalar_field(grid)
        interior = interior_mask(grid)
        gradient = grad(field, GradScheme.LEAST_SQUARES)
        expected = torch.tensor(
            expected_row, dtype=grid.dtype, device=grid.device
        )
        torch.testing.assert_close(
            gradient[interior],
            expected.expand_as(gradient[interior]),
            atol=1e-12,
            rtol=1e-12,
        )


def test_constant_field_has_zero_gauss_and_least_squares_gradient() -> None:
    """A constant with zero-gradient boundaries has a zero cell gradient."""
    grid = make_grid((4, 4, 1))
    field = correct_boundary(
        CellField.uniform(
            grid, 3.0, dimless, name=field_name("const")
        ).with_boundary_conditions(
            {name: ZeroGradientBC() for name in grid.patches}
        )
    )
    zeros = torch.zeros(
        (grid.num_cells, 3), dtype=grid.dtype, device=grid.device
    )
    for scheme in (GradScheme.GAUSS_LINEAR, GradScheme.LEAST_SQUARES):
        torch.testing.assert_close(
            grad(field, scheme), zeros, atol=1e-12, rtol=1e-12
        )


def test_vector_gradient_keeps_component_then_derivative_axes() -> None:
    """A nonsymmetric Jacobian detects a swapped component axis.

    The stored gradient is ``(cell, component, derivative)``. Neumann
    data on each Cartesian patch is ``J n`` for the outward normal.
    """
    grid = make_grid((3, 3, 3), upper=(1.0, 1.0, 1.0), empty=())
    jacobian = torch.tensor(
        [[1.0, 2.0, -3.0], [4.0, -2.0, 1.0], [0.5, 3.0, 2.0]],
        dtype=grid.dtype,
        device=grid.device,
    )
    data = grid.cell_centers @ jacobian.T
    patches = {}
    for name, blocks in grid.patches.items():
        block = blocks[0]
        normal = block.Sf / block.mag_Sf.clamp_min(1e-30)[:, None]
        patches[name] = NeumannBC(normal @ jacobian.T)
    field = correct_boundary(
        CellField(
            grid, data, dimless, name=field_name("U")
        ).with_boundary_conditions(patches)
    )
    assert field.component_shape == (3,)

    gradient = grad(field, GradScheme.GAUSS_LINEAR)

    assert gradient.shape == (grid.num_cells, 3, 3)
    torch.testing.assert_close(
        gradient, jacobian.expand_as(gradient), atol=1e-12, rtol=1e-12
    )
    least_squares = grad(field, GradScheme.LEAST_SQUARES)
    torch.testing.assert_close(
        least_squares, jacobian.expand_as(least_squares), atol=1e-12, rtol=1e-12
    )
