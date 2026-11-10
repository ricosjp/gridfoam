"""Surface-normal gradient of a linear field on orthogonal faces.

On a uniform Cartesian mesh the owner--neighbour line is normal to the
face, so ``orthogonal`` and ``uncorrected`` both return the exact slope.
On one refinement level the same two-point value stays exact on
regular faces. Hanging faces are skewed, so the two-point slope is not
the face-normal derivative of ``x``.
"""

from __future__ import annotations

import torch
from tests.helpers import linear_scalar_field, make_grid, refined_grid

from gridfoam.core.grid.interface import IGrid
from gridfoam.fv import sn_grad
from gridfoam.meta.enums import SnGradScheme


def _normal_slope(grid: IGrid, slope: float = 1.0) -> torch.Tensor:
    """``slope * n_x`` on single-sided faces, ``n`` along ``Sf``.

    Parameters
    ----------
    grid : IGrid
        Grid whose internal area vectors define the face normals.
    slope : float, optional
        Derivative of the scalar ``slope * x``.

    Returns
    -------
    torch.Tensor
        Exact normal derivative, shape ``[Fs]``.
    """
    area = grid.internal.Sf_s
    normal = (
        area / torch.linalg.vector_norm(area, dim=1).clamp_min(1e-30)[:, None]
    )
    return slope * normal[:, 0]


def test_sn_grad_of_linear_field_on_orthogonal_grid() -> None:
    """``snGrad(x)`` equals ``n_x`` on every internal face of a uniform mesh."""
    grid = make_grid((4, 4, 1))
    field = linear_scalar_field(grid)
    expected = _normal_slope(grid)
    for scheme in (SnGradScheme.ORTHOGONAL, SnGradScheme.UNCORRECTED):
        result = sn_grad(field, scheme)
        torch.testing.assert_close(
            result.single, expected, atol=1e-12, rtol=1e-12
        )


def test_sn_grad_two_point_is_exact_only_on_regular_faces() -> None:
    """Refined regular faces match ``n_x``; hanging faces do not.

    The hanging-face correction is not required to restore the exact
    normal slope of a linear field on this mesh.
    """
    grid = refined_grid()
    field = linear_scalar_field(grid)
    expected = _normal_slope(grid)
    result = sn_grad(field, SnGradScheme.UNCORRECTED).single
    hanging = grid.internal.hang_idx
    regular = torch.ones(result.shape[0], dtype=torch.bool, device=grid.device)
    regular[hanging] = False
    assert hanging.numel() > 0
    torch.testing.assert_close(
        result[regular], expected[regular], atol=1e-12, rtol=1e-12
    )
    assert float((result[hanging] - expected[hanging]).abs().max()) > 1e-3
