"""Turbulence field helpers: scalar checks, extrapolation and bounding.

The solve that applies the bound is tested with
``TurbulenceTransportEquation`` in ``test_equation.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.field_names import FieldName
from gridfoam.physics.turbulence._fields import (
    InletOutletBoundary,
    clamp_and_correct,
    extrapolated,
    require_scalar,
)
from gridfoam.physics.turbulence.interfaces import IFieldBoundary
from gridfoam.utils.dimensions import (
    dimless,
    dimTurbulentKineticEnergy,
    dimViscosity,
)

if TYPE_CHECKING:
    from tests.helpers.shear_flow import ShearFlow

DTYPE = torch.float64


class _RecordingBoundary(IFieldBoundary):
    """Leave the boundary unevaluated and record each field it sees."""

    def __init__(self) -> None:
        self.seen: list[CellField] = []

    @override
    def correct(self, field: CellField) -> CellField:
        self.seen.append(field)
        return field


class TestErrorHandling:
    def test_missing_scalar_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="k must be a scalar cell field"):
            require_scalar(None, FieldName("k"))

    def test_vector_field_is_rejected_as_a_scalar(
        self, flow: ShearFlow
    ) -> None:
        with pytest.raises(ValueError, match="k must be a scalar cell field"):
            require_scalar(
                flow.velocity().with_name(FieldName("k")), FieldName("k")
            )

    def test_scalar_with_another_name_is_rejected(
        self, flow: ShearFlow
    ) -> None:
        field = flow.scalar("epsilon", 1.0, dimTurbulentKineticEnergy)
        with pytest.raises(ValueError, match="k requires the field name k"):
            require_scalar(field, FieldName("k"))


class TestNumerics:
    def test_require_scalar_returns_the_field(self, flow: ShearFlow) -> None:
        field = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
        assert require_scalar(field, FieldName("k")) is field

    def test_extrapolated_is_a_zero_gradient_scalar(
        self, flow: ShearFlow
    ) -> None:
        like = flow.nu()
        data = torch.linspace(1.0, 2.0, flow.grid.num_cells, dtype=DTYPE)
        field = extrapolated(like, data, FieldName("dk_eff"))
        torch.testing.assert_close(field.data, data)
        assert field.name == "dk_eff"
        assert field.dimension == dimViscosity
        assert field.boundary is not None
        assert field.boundary.values is not None
        assert set(field.boundary.patches) == set(flow.grid.patches)

    def test_extrapolated_uses_an_explicit_dimension(
        self, flow: ShearFlow
    ) -> None:
        field = extrapolated(
            flow.nu(),
            torch.ones(flow.grid.num_cells, dtype=DTYPE),
            FieldName("k"),
            dimless,
        )
        assert field.dimension == dimless

    @pytest.mark.parametrize("value", [-1.0, 0.0])
    def test_clamp_replaces_a_nonpositive_cell_by_its_face_average(
        self, flow: ShearFlow, value: float
    ) -> None:
        # Cell 5 is interior with four neighbours of value 2, so its
        # face values are 1 and the average is 1.
        data = torch.full((flow.grid.num_cells,), 2.0, dtype=DTYPE)
        data[5] = value
        field = flow.scalar("k", 2.0, dimTurbulentKineticEnergy).with_data(data)
        bounded = clamp_and_correct(field, 0.0, InletOutletBoundary(flow.phi()))
        expected = data.clone()
        expected[5] = 1.0
        torch.testing.assert_close(bounded.data, expected)

    def test_clamp_raises_a_small_positive_cell_to_the_floor(
        self, flow: ShearFlow
    ) -> None:
        data = torch.full((flow.grid.num_cells,), 2.0, dtype=DTYPE)
        data[5] = 0.2
        data[6] = -1.0
        field = flow.scalar("k", 2.0, dimTurbulentKineticEnergy).with_data(data)
        bounded = clamp_and_correct(field, 0.5, InletOutletBoundary(flow.phi()))
        assert bounded.data[5] == pytest.approx(0.5)
        assert torch.all(bounded.data >= 0.5)

    def test_clamp_leaves_a_valid_field_untouched(
        self, flow: ShearFlow
    ) -> None:
        data = torch.linspace(0.5, 3.0, flow.grid.num_cells, dtype=DTYPE)
        field = flow.scalar("k", 1.0, dimTurbulentKineticEnergy).with_data(data)
        torch.testing.assert_close(
            clamp_and_correct(field, 0.1, InletOutletBoundary(flow.phi())).data,
            data,
        )

    def test_clamp_corrects_the_boundary_once_with_the_supplied_update(
        self, flow: ShearFlow
    ) -> None:
        boundary = _RecordingBoundary()
        field = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
        clamp_and_correct(field, 0.1, boundary)
        assert len(boundary.seen) == 1

    @pytest.mark.gpu
    def test_clamp_matches_cuda(self) -> None:
        def run(grid: IGrid, data: Tensor) -> Tensor:
            field = CellField(
                grid, data, dimTurbulentKineticEnergy, name=FieldName("k")
            )
            return clamp_and_correct(field, 0.1, _RecordingBoundary()).data

        grid = make_grid()
        # Per-device linspace rounding can switch which cells satisfy k > 0.
        data = torch.linspace(-1.0, 2.0, grid.num_cells, dtype=DTYPE)
        data[5] = 0.0
        data[6] = torch.finfo(DTYPE).eps
        assert_matches_cuda(run, grid, data)
