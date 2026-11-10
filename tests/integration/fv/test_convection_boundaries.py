"""Convection boundary transport follows the corrected face value.

With every internal flux left at zero, ``implicit_div`` reduces to the
boundary contribution ``phi_b psi_b``. A fixed value does not enter the
diagonal. ``inletOutlet`` uses the prescribed value only on inflow.
``Gauss linear`` advection of ``x`` by ``U = (1, 0, 0)`` has divergence 1.
"""

from __future__ import annotations

from pathlib import Path

import torch
from tests.helpers import immersed_plane_grid, make_grid

from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    NeumannBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.flow import InletOutletBC
from gridfoam.boundary.conditions.types import BoundaryCondition
from gridfoam.boundary.correct import (
    correct_boundary,
    evaluate_local_boundaries,
)
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.interface import IGrid
from gridfoam.fv import implicit_div
from gridfoam.meta.enums import (
    BoundaryKind,
    DivScheme,
    DomainBoundaryPatch,
    FaceSide,
)
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless, dimVolumetricFlux

_EMPTY = (
    DomainBoundaryPatch.Y_MINUS,
    DomainBoundaryPatch.Y_PLUS,
    DomainBoundaryPatch.Z_MINUS,
    DomainBoundaryPatch.Z_PLUS,
)


def _channel() -> IGrid:
    """Four-cell channel with empty spanwise patches.

    Returns
    -------
    IGrid
        Cartesian grid of resolution ``(4, 1, 1)``.
    """
    return make_grid((4, 1, 1), empty=_EMPTY)


def _outlet_flux(grid: IGrid, value: float) -> FaceField:
    """Put ``value`` on ``xPlus`` and leave every other face at zero.

    Parameters
    ----------
    grid : IGrid
        Channel grid.
    value : float
        Outward flux written on the outlet patch.

    Returns
    -------
    FaceField
        Scalar flux.
    """
    phi = FaceField.zeros(grid, dimVolumetricFlux)
    for block in grid.patches[DomainBoundaryPatch.X_PLUS]:
        phi = phi.scatter_boundary_side(
            block.kind,
            block.side,
            block.idx,
            torch.full(
                (block.num_faces,), value, dtype=grid.dtype, device=grid.device
            ),
        )
    return phi


def _scalar(grid: IGrid, cell: float, outlet: BoundaryCondition) -> CellField:
    """Uniform scalar with a chosen outlet condition.

    Parameters
    ----------
    grid : IGrid
        Channel grid.
    cell : float
        Value stored in every cell.
    outlet : BoundaryCondition
        Condition on ``xPlus``. Other real patches are zero-gradient.

    Returns
    -------
    CellField
        Field with conditions attached. Coupled conditions are not yet
        evaluated.
    """
    patches = {
        DomainBoundaryPatch.X_MINUS: ZeroGradientBC(),
        DomainBoundaryPatch.X_PLUS: outlet,
        DomainBoundaryPatch.Y_MINUS: EmptyBC(),
        DomainBoundaryPatch.Y_PLUS: EmptyBC(),
        DomainBoundaryPatch.Z_MINUS: EmptyBC(),
        DomainBoundaryPatch.Z_PLUS: EmptyBC(),
    }
    return CellField.uniform(
        grid, cell, dimless, name=field_name("q"), boundary_conditions=patches
    )


def _transport(field: CellField, phi: FaceField) -> torch.Tensor:
    """``A psi - b`` of upwind convection.

    Parameters
    ----------
    field : CellField
        Corrected convected field.
    phi : FaceField
        Scalar face flux.

    Returns
    -------
    torch.Tensor
        Cell residual of the matrix action, shape ``[C]``.
    """
    matrix = implicit_div(phi, field, DivScheme.GAUSS_UPWIND)
    return matrix.multiply(field.data) - matrix.source


def test_fixed_outlet_uses_the_prescribed_value() -> None:
    """A Dirichlet face contributes ``phi_b psi_b`` and no diagonal."""
    grid = _channel()
    phi = _outlet_flux(grid, 2.0)
    field = correct_boundary(_scalar(grid, 3.0, DirichletBC(torch.tensor(7.0))))
    cells = grid.patches[DomainBoundaryPatch.X_PLUS][0].adj_cells
    expected = torch.zeros_like(field.data)
    expected.index_add_(
        0,
        cells,
        torch.full(
            (cells.numel(),), 14.0, dtype=grid.dtype, device=grid.device
        ),
    )

    matrix = implicit_div(phi, field, DivScheme.GAUSS_UPWIND)

    torch.testing.assert_close(
        matrix.multiply(field.data) - matrix.source,
        expected,
        atol=1e-12,
        rtol=0.0,
    )
    torch.testing.assert_close(
        matrix.diag, torch.zeros_like(matrix.diag), atol=1e-12, rtol=0.0
    )


def test_zero_gradient_outlet_uses_the_cell_value() -> None:
    """Zero gradient convects the adjacent cell value."""
    grid = _channel()
    phi = _outlet_flux(grid, 2.0)
    field = correct_boundary(_scalar(grid, 3.0, ZeroGradientBC()))
    cells = grid.patches[DomainBoundaryPatch.X_PLUS][0].adj_cells
    expected = torch.zeros_like(field.data)
    expected.index_add_(
        0,
        cells,
        torch.full((cells.numel(),), 6.0, dtype=grid.dtype, device=grid.device),
    )
    torch.testing.assert_close(
        _transport(field, phi), expected, atol=1e-12, rtol=0.0
    )


def test_neumann_outlet_adds_the_distance_times_gradient() -> None:
    """A fixed gradient extrapolates ``psi_b = psi_O + |d| g``."""
    grid = _channel()
    phi = _outlet_flux(grid, 2.0)
    block = grid.patches[DomainBoundaryPatch.X_PLUS][0]
    gradient = 2.0
    field = correct_boundary(
        _scalar(grid, 3.0, NeumannBC(torch.tensor(gradient)))
    )
    face_value = 3.0 + float(block.mag_d[0]) * gradient
    expected = torch.zeros_like(field.data)
    expected.index_add_(
        0,
        block.adj_cells,
        torch.full(
            (block.num_faces,),
            2.0 * face_value,
            dtype=grid.dtype,
            device=grid.device,
        ),
    )
    torch.testing.assert_close(
        _transport(field, phi), expected, atol=1e-12, rtol=1e-12
    )


def test_inlet_outlet_uses_the_prescribed_value_on_inflow() -> None:
    """Negative boundary flux selects the inlet value of ``inletOutlet``."""
    grid = _channel()
    phi = _outlet_flux(grid, -2.0)
    raw = _scalar(grid, 3.0, InletOutletBC(torch.tensor(7.0)))
    evaluations = evaluate_local_boundaries(raw)
    for name, condition in raw.boundary.patches.items():
        if isinstance(condition, InletOutletBC):
            for block in grid.patches[name]:
                evaluations[name, block.kind, block.side] = condition.evaluate(
                    raw, block, phi=phi
                )
    field = correct_boundary(raw, evaluations)
    cells = grid.patches[DomainBoundaryPatch.X_PLUS][0].adj_cells
    expected = torch.zeros_like(field.data)
    expected.index_add_(
        0,
        cells,
        torch.full(
            (cells.numel(),), -14.0, dtype=grid.dtype, device=grid.device
        ),
    )
    torch.testing.assert_close(
        _transport(field, phi), expected, atol=1e-12, rtol=0.0
    )


def test_linear_advection_of_x_has_unit_divergence() -> None:
    """``div(phi, x)`` with ``phi = Sf_x`` equals 1 in every cell."""
    grid = _channel()
    data = grid.cell_centers[:, 0]
    field = correct_boundary(
        CellField(
            grid, data, dimless, name=field_name("q")
        ).with_boundary_conditions(
            {
                DomainBoundaryPatch.X_MINUS: DirichletBC(torch.tensor(0.0)),
                DomainBoundaryPatch.X_PLUS: DirichletBC(torch.tensor(1.0)),
                DomainBoundaryPatch.Y_MINUS: EmptyBC(),
                DomainBoundaryPatch.Y_PLUS: EmptyBC(),
                DomainBoundaryPatch.Z_MINUS: EmptyBC(),
                DomainBoundaryPatch.Z_PLUS: EmptyBC(),
            }
        )
    )
    phi = FaceField.zeros(grid, dimVolumetricFlux).with_single(
        grid.internal.Sf_s[:, 0]
    )
    for kind, side in grid.boundary_keys:
        phi = phi.with_boundary_side(
            kind, side, grid.boundary_Sf(kind, side)[:, 0]
        )
    matrix = implicit_div(phi, field, DivScheme.GAUSS_LINEAR)
    derivative = (
        matrix.multiply(field.data) - matrix.source
    ) / grid.cell_volumes
    torch.testing.assert_close(
        derivative, torch.ones_like(derivative), atol=1e-12, rtol=0.0
    )


def test_immersed_dirichlet_face_is_transported(tmp_path: Path) -> None:
    """An immersed Dirichlet face contributes ``phi_b`` times the wall value."""
    grid = immersed_plane_grid(tmp_path, 8, 0.3)
    assert grid.boundary_side_size(BoundaryKind.IMMERSED) > 0
    wall = next(
        name
        for name in grid.patches
        if not isinstance(name, DomainBoundaryPatch)
    )
    patches = {}
    for name, blocks in grid.patches.items():
        if name == wall:
            patches[name] = DirichletBC(torch.tensor(7.0, dtype=grid.dtype))
        elif blocks and all(block.Sf.abs().sum() == 0 for block in blocks):
            patches[name] = EmptyBC()
        else:
            patches[name] = ZeroGradientBC()
    field = correct_boundary(
        CellField.uniform(
            grid, 3.0, dimless, name=field_name("q")
        ).with_boundary_conditions(patches)
    )
    phi = FaceField.zeros(grid, dimVolumetricFlux).with_boundary_side(
        BoundaryKind.IMMERSED,
        FaceSide.OWNER,
        torch.full(
            (grid.boundary_side_size(BoundaryKind.IMMERSED),),
            2.0,
            dtype=grid.dtype,
            device=grid.device,
        ),
    )
    cells = grid.boundary_cells(BoundaryKind.IMMERSED, FaceSide.OWNER)
    expected = torch.zeros_like(field.data)
    expected.index_add_(
        0,
        cells,
        torch.full(
            (cells.numel(),), 14.0, dtype=grid.dtype, device=grid.device
        ),
    )
    torch.testing.assert_close(
        _transport(field, phi), expected, atol=1e-12, rtol=0.0
    )
