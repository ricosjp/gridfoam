"""Linear cell-to-face interpolation on uniform and once-refined meshes.

On a uniform mesh the face centre lies on the owner--neighbour segment,
so the two-point value of a linear field is the face-centre value and
the hanging-face correction is idle. On a refined mesh that correction
is applied only on hanging faces; regular faces stay at the two-point
value.
"""

from __future__ import annotations

import torch
from tests.helpers import linear_scalar_field, make_grid, refined_grid

from gridfoam.boundary.conditions.basic import EmptyBC, ZeroGradientBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.fv import interpolate
from gridfoam.fv.interpolate.weights import linear_face_values
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless


def test_linear_interpolation_is_exact_on_a_uniform_mesh() -> None:
    """Internal faces of ``x`` match the face-centre coordinate."""
    grid = make_grid((4, 4, 1))
    field = linear_scalar_field(grid)
    face_x = grid.face_centers[grid.internal.single_idx, 0]

    two_point = linear_face_values(grid, field.data)
    interpolated = interpolate(field)

    torch.testing.assert_close(two_point, face_x, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(
        interpolated.single, face_x, atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(
        interpolated.single, two_point, atol=1e-12, rtol=1e-12
    )


def test_hanging_correction_leaves_regular_faces_unchanged() -> None:
    """Regular refined faces keep the exact two-point value of ``x``."""
    grid = refined_grid()
    field = linear_scalar_field(grid)
    face_x = grid.face_centers[grid.internal.single_idx, 0]
    hanging = grid.internal.hang_idx
    regular = torch.ones(face_x.shape[0], dtype=torch.bool, device=grid.device)
    regular[hanging] = False
    assert hanging.numel() > 0

    interpolated = interpolate(field).single

    torch.testing.assert_close(
        interpolated[regular], face_x[regular], atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(
        interpolated[regular],
        linear_face_values(grid, field.data)[regular],
        atol=1e-12,
        rtol=1e-12,
    )


def test_zero_gradient_boundary_copies_the_adjacent_cell() -> None:
    """A corrected zero-gradient boundary is the adjacent cell value."""
    grid = make_grid((4, 4, 1))
    data = grid.cell_centers.clone()
    patches = {}
    for name, blocks in grid.patches.items():
        if blocks and all(block.Sf.abs().sum() == 0 for block in blocks):
            patches[name] = EmptyBC()
        else:
            patches[name] = ZeroGradientBC()
    field = correct_boundary(
        CellField(
            grid, data, dimless, name=field_name("U")
        ).with_boundary_conditions(patches)
    )
    assert field.component_shape == (3,)

    interpolated = interpolate(field)

    assert interpolated.component_shape == (3,)
    face_centres = grid.face_centers[grid.internal.single_idx]
    torch.testing.assert_close(
        interpolated.single, face_centres, atol=1e-12, rtol=1e-12
    )
    for kind, side in grid.boundary_keys:
        cells = grid.boundary_cells(kind, side)
        torch.testing.assert_close(
            interpolated.boundary_side(kind, side),
            field.data[cells],
            atol=0.0,
            rtol=0.0,
        )
