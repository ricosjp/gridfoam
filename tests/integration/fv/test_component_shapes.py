"""Vector component shape through the operators that accept it.

A velocity has ``component_shape == (3,)``. ``grad`` appends the
derivative axis, ``div`` contracts it, and ``sn_grad``, ``interpolate``,
``laplacian`` and ``ddt`` keep the three components. ``reconstruct``
accepts a scalar flux only.
"""

from __future__ import annotations

import pytest
import torch
from tests.helpers import make_grid

from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.interface import IGrid
from gridfoam.fv import (
    ddt,
    div,
    grad,
    implicit_div,
    interpolate,
    laplacian,
    reconstruct,
    sn_grad,
)
from gridfoam.meta.enums import (
    DdtScheme,
    DivScheme,
    LaplacianScheme,
    SnGradScheme,
)
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless, dimVolumetricFlux


def _velocity(grid: IGrid) -> CellField:
    """Cell velocity ``(x, y, z)`` with the same Dirichlet data on faces.

    Empty patches, if any, receive ``EmptyBC``. This cube has none.

    Parameters
    ----------
    grid : IGrid
        Cartesian grid.

    Returns
    -------
    CellField
        Corrected vector field.
    """
    data = grid.cell_centers.clone()
    patches = {}
    for name, blocks in grid.patches.items():
        if blocks and all(block.Sf.abs().sum() == 0 for block in blocks):
            patches[name] = EmptyBC()
            continue
        block = blocks[0]
        patches[name] = DirichletBC(
            grid.boundary_centers(block.kind, block.side)[block.idx]
        )
    return correct_boundary(
        CellField(
            grid, data, dimless, name=field_name("U")
        ).with_boundary_conditions(patches)
    )


def test_vector_field_keeps_three_components_through_operators() -> None:
    """Operators keep or contract the three velocity components."""
    grid = make_grid((4, 4, 4), upper=(1.0, 1.0, 1.0), empty=())
    velocity = _velocity(grid)
    assert velocity.component_shape == (3,)

    gradient = grad(velocity)
    assert gradient.shape == (grid.num_cells, 3, 3)
    identity = torch.eye(3, dtype=grid.dtype, device=grid.device)
    torch.testing.assert_close(
        gradient, identity.expand_as(gradient), atol=1e-12, rtol=1e-12
    )

    divergence = div(velocity)
    assert divergence.shape == (grid.num_cells,)
    torch.testing.assert_close(
        divergence, torch.full_like(divergence, 3.0), atol=1e-12, rtol=1e-12
    )

    normal = sn_grad(velocity, SnGradScheme.ORTHOGONAL)
    assert normal.component_shape == (3,)
    interpolated = interpolate(velocity)
    assert interpolated.component_shape == (3,)
    torch.testing.assert_close(
        interpolated.single,
        grid.face_centers[grid.internal.single_idx],
        atol=1e-12,
        rtol=1e-12,
    )

    diffusion = laplacian(
        1.0, velocity, LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL
    )
    assert diffusion.component_shape == (3,)
    assert diffusion.source.shape == (grid.num_cells, 3)

    stored = velocity.store_old_time(0.1)
    updated = stored.with_data(stored.data + 1.0)
    transient = ddt(updated, 0.1, DdtScheme.EULER)
    assert transient.component_shape == (3,)
    action = transient.multiply(updated.data) - transient.source
    expected = (grid.cell_volumes / 0.1)[:, None] * torch.ones_like(
        updated.data
    )
    torch.testing.assert_close(action, expected, atol=1e-12, rtol=1e-12)

    phi = FaceField.zeros(grid, dimVolumetricFlux).with_single(
        grid.internal.Sf_s[:, 0]
    )
    convection = implicit_div(phi, velocity, DivScheme.GAUSS_UPWIND)
    assert convection.component_shape == (3,)


def test_reconstruct_rejects_a_vector_flux() -> None:
    """``reconstruct`` is scalar-only and is not forced to accept ``(3,)``."""
    grid = make_grid((2, 2, 2), upper=(1.0, 1.0, 1.0), empty=())
    phi = FaceField.zeros(grid, dimVolumetricFlux, component_shape=(3,))
    with pytest.raises(ValueError, match="scalar"):
        reconstruct(phi)
