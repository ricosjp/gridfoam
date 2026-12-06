"""Boundary-condition storage and calculated-face linearisation."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.fields import linear_scalar_field
from torch import Tensor

from gridfoam.boundary.conditions.basic import ZeroGradientBC
from gridfoam.core.fields.boundary import (
    BoundaryField,
    calculated_boundary,
    combine_boundary_psi,
    require_boundary,
    require_implicit_boundary,
)
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.meta.enums import BoundaryKind, FaceSide
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless


def _jump(grid: AxisProjectedGrid) -> Tensor:
    """``(psi_b - psi_O) / |d|`` from a calculated linearisation."""
    psi = FaceField.filled(grid, dimless, 4.0, name=field_name("p"))
    evaluation = calculated_boundary(psi)
    owner = torch.full(
        (grid.boundary_side_size(BoundaryKind.DOMAIN),),
        1.5,
        dtype=grid.dtype,
        device=grid.device,
    )
    internal = evaluation.gradient_internal.boundary_side(
        BoundaryKind.DOMAIN, FaceSide.OWNER
    )
    explicit = evaluation.gradient_boundary.boundary_side(
        BoundaryKind.DOMAIN, FaceSide.OWNER
    )
    return internal * owner + explicit


class TestErrorHandling:
    """Missing patches and boundaries that cannot enter a matrix."""

    def test_patch_names_not_matching_grid_raise(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        with pytest.raises(ValueError, match="boundary patches"):
            BoundaryField.create_conditions_only(
                cartesian_grid, {"missing": ZeroGradientBC()}
            )

    def test_require_boundary_before_correction_raises(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = CellField.zeros(cartesian_grid, dimless, name=field_name("c"))
        with pytest.raises(ValueError, match="correct_boundary"):
            require_boundary(field)

    def test_require_implicit_on_calculated_boundary_raises(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        base = CellField.zeros(cartesian_grid, dimless, name=field_name("c"))
        psi = FaceField.filled(cartesian_grid, dimless, 1.0)
        derived = base.as_calculated(base.data, psi, dimless)
        with pytest.raises(ValueError, match="calculatedFvPatchField"):
            require_implicit_boundary(derived)

    def test_combine_with_uncorrected_operand_raises(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        left = linear_scalar_field(cartesian_grid)
        right = CellField.zeros(cartesian_grid, dimless, name=field_name("c"))
        with pytest.raises(ValueError, match="correct_boundary"):
            combine_boundary_psi(left, right, torch.add, dimless)


class TestNumerics:
    """Calculated ``snGrad`` is the face jump over the wall distance."""

    def test_empty_conditions_give_no_boundary(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        assert BoundaryField.create_conditions_only(cartesian_grid, {}) is None

    def test_calculated_gradient_matches_the_face_jump(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        grid = cartesian_grid
        distance = grid.boundary_distance(BoundaryKind.DOMAIN, FaceSide.OWNER)
        owner = torch.full_like(distance, 1.5)
        expected = (4.0 - owner) / distance
        torch.testing.assert_close(_jump(grid), expected)

    def test_combine_adds_face_values(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        grid = cartesian_grid
        base = CellField.zeros(grid, dimless, name=field_name("c"))
        left = base.as_calculated(
            base.data + 2.0, FaceField.filled(grid, dimless, 2.0), dimless
        )
        right = base.as_calculated(
            base.data + 5.0, FaceField.filled(grid, dimless, 5.0), dimless
        )
        combined = combine_boundary_psi(left, right, torch.add, dimless)
        torch.testing.assert_close(
            combined.domain, torch.full_like(combined.domain, 7.0)
        )

    @pytest.mark.gpu
    def test_calculated_gradient_matches_cuda(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        assert_matches_cuda(_jump, cartesian_grid)
