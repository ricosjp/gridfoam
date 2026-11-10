"""Packed faces keep single, domain, then both immersed sides."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from tests.helpers.grids import immersed_plane_grid

from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv import interpolate, laplacian
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import BoundaryKind, LaplacianScheme
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless


def _conditions(
    grid: AxisProjectedGrid,
    value: torch.Tensor,
) -> dict[PatchName, DirichletBC | EmptyBC]:
    """Dirichlet ``value`` on patches with area, ``EmptyBC`` otherwise.

    Parameters
    ----------
    grid : AxisProjectedGrid
        Grid whose patches receive a condition.
    value : torch.Tensor
        Uniform Dirichlet value, shape ``[*component_shape]``.

    Returns
    -------
    dict
        One condition for every patch on ``grid``.
    """
    conditions: dict[PatchName, DirichletBC | EmptyBC] = {}
    for name, blocks in grid.patches.items():
        if all(block.Sf.abs().sum().item() == 0.0 for block in blocks):
            conditions[name] = EmptyBC()
        else:
            conditions[name] = DirichletBC(value)
    return conditions


def test_pack_row_count_without_immersed_faces(
    small_axis_projected_grid: AxisProjectedGrid,
) -> None:
    """A body-free grid packs single-sided faces and the domain side."""
    grid = small_axis_projected_grid
    phi = FaceField.zeros(grid, dimless)
    n_expected = phi.single.shape[0] + phi.domain.shape[0]
    assert phi.immersed_owner.shape[0] == 0
    assert phi.immersed_neighbour.shape[0] == 0
    assert phi.pack().shape[0] == n_expected
    assert grid.packed_face_rows == n_expected


def test_pack_row_count_includes_both_immersed_sides(tmp_path: Path) -> None:
    """An immersed grid adds the owner side and the neighbour side."""
    grid = immersed_plane_grid(tmp_path, 4, 0.3)
    phi = FaceField.zeros(grid, dimless)
    n_immersed = grid.boundary_side_size(BoundaryKind.IMMERSED)
    n_expected = phi.single.shape[0] + phi.domain.shape[0] + 2 * n_immersed
    assert n_immersed > 0
    assert phi.immersed_owner.shape[0] == n_immersed
    assert phi.immersed_neighbour.shape[0] == n_immersed
    assert phi.pack().shape[0] == n_expected
    assert grid.packed_face_rows == n_expected


def test_from_packed_roundtrip_preserves_blocks(tmp_path: Path) -> None:
    """``from_packed(pack(phi))`` restores every face block."""
    grid = immersed_plane_grid(tmp_path, 4, 0.3)
    phi = FaceField.zeros(grid, dimless, (3,))
    phi.single.fill_(1.0)
    phi.domain.fill_(2.0)
    phi.immersed_owner.fill_(3.0)
    phi.immersed_neighbour.fill_(4.0)

    restored = FaceField.from_packed(grid, phi.pack(), dimless)
    assert torch.equal(restored.single, phi.single)
    assert torch.equal(restored.domain, phi.domain)
    assert torch.equal(restored.immersed_owner, phi.immersed_owner)
    assert torch.equal(restored.immersed_neighbour, phi.immersed_neighbour)


def test_from_packed_rejects_wrong_row_count(
    small_axis_projected_grid: AxisProjectedGrid,
) -> None:
    """The packed row count must equal ``packed_face_rows``."""
    grid = small_axis_projected_grid
    phi = FaceField.zeros(grid, dimless)
    with pytest.raises(ValueError, match="packed rows"):
        FaceField.from_packed(grid, phi.pack()[:-1], dimless)


def test_from_packed_keeps_the_trailing_component_shape(
    small_axis_projected_grid: AxisProjectedGrid,
) -> None:
    """The axes after the face row are the component shape."""
    grid = small_axis_projected_grid
    packed = torch.zeros(
        (grid.packed_face_rows, 3),
        dtype=grid.dtype,
        device=grid.device,
    )
    restored = FaceField.from_packed(grid, packed, dimless)
    assert restored.component_shape == (3,)
    assert restored.single.shape[1:] == (3,)
    assert restored.domain.shape[1:] == (3,)


def test_pack_layout_is_single_domain_then_immersed_sides(
    tmp_path: Path,
) -> None:
    """Packed axis 0 is ``[single | domain | owner | neighbour]``."""
    grid = immersed_plane_grid(tmp_path, 4, 0.3)
    phi = FaceField.zeros(grid, dimless)
    phi.single.fill_(1.0)
    phi.domain.fill_(2.0)
    phi.immersed_owner.fill_(3.0)
    phi.immersed_neighbour.fill_(4.0)
    packed = phi.pack()
    n_single = phi.single.shape[0]
    n_domain = phi.domain.shape[0]
    n_immersed = phi.immersed_owner.shape[0]
    owner_end = n_single + n_domain + n_immersed
    assert torch.equal(packed[:n_single], phi.single)
    assert torch.equal(packed[n_single : n_single + n_domain], phi.domain)
    assert torch.equal(
        packed[n_single + n_domain : owner_end],
        phi.immersed_owner,
    )
    assert torch.equal(packed[owner_end:], phi.immersed_neighbour)


@pytest.mark.parametrize("component_shape", [(), (3,), (3, 3)])
def test_constant_dirichlet_fills_immersed_faces(
    tmp_path: Path,
    component_shape: tuple[int, ...],
) -> None:
    """A constant Dirichlet value is the immersed face value.

    The Laplacian of that field then balances: ``A psi`` equals the
    source.
    """
    grid = immersed_plane_grid(tmp_path, 4, 0.3)
    n_components = math.prod(component_shape)
    value = torch.arange(
        1,
        n_components + 1,
        dtype=grid.dtype,
        device=grid.device,
    ).reshape(component_shape)
    field = CellField.uniform(
        grid,
        value,
        dimless,
        boundary_conditions=_conditions(grid, value),
        name=field_name("q"),
    )
    field = correct_boundary(field)
    face = interpolate(field)
    n_immersed = grid.boundary_side_size(BoundaryKind.IMMERSED)
    for block in (face.immersed_owner, face.immersed_neighbour):
        assert block.shape == (n_immersed, *component_shape)
        torch.testing.assert_close(block, value.expand_as(block))
    matrix = laplacian(
        0.2,
        field,
        LaplacianScheme.GAUSS_LINEAR_CORRECTED,
    )
    torch.testing.assert_close(
        matrix.multiply(field.data),
        matrix.source,
        atol=1e-12,
        rtol=1e-12,
    )
    for side in (grid.owner_side_face, grid.neighbour_side_face):
        assert side.is_near.shape == (n_immersed,)
        assert side.is_near.dtype == torch.bool
