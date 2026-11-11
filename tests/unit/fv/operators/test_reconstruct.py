"""Reconstruction of a cell velocity from its face flux."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.operators.flux import flux
from gridfoam.fv.operators.reconstruct import reconstruct
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimVelocity


def _unit_velocity(grid: AxisProjectedGrid) -> CellField:
    data = torch.zeros(grid.num_cells, 3, dtype=grid.dtype, device=grid.device)
    data[:, 0] = 1.0
    field = CellField(grid, data, dimVelocity, name=field_name("U"))
    value = torch.tensor([1.0, 0.0, 0.0], dtype=grid.dtype, device=grid.device)
    patches: dict[PatchName, DirichletBC | EmptyBC] = {}
    for name, blocks in grid.patches.items():
        if not blocks:
            continue
        if all(block.Sf.abs().sum() == 0 for block in blocks):
            patches[name] = EmptyBC()
        else:
            patches[name] = DirichletBC(value)
    return correct_boundary(field.with_boundary_conditions(patches))


def _recovered(grid: AxisProjectedGrid) -> Tensor:
    return reconstruct(flux(_unit_velocity(grid)))


class TestErrorHandling:
    """Reconstruction reads a scalar flux."""

    def test_vector_flux_is_rejected(self) -> None:
        grid = make_grid()
        phi = FaceField.zeros(grid, dimVelocity, (3,))
        with pytest.raises(ValueError, match="scalar face flux"):
            reconstruct(phi)


class TestNumerics:
    """The flux of a unit velocity reconstructs that velocity."""

    def test_constant_velocity_is_recovered(self) -> None:
        grid = make_grid()
        recovered = _recovered(grid)
        expected = torch.zeros_like(recovered)
        expected[:, 0] = 1.0
        torch.testing.assert_close(recovered, expected)

    @pytest.mark.gpu
    def test_constant_velocity_matches_cuda(self) -> None:
        assert_matches_cuda(_recovered, make_grid())
