"""The inputs every ``nut`` formula reads through ``NutInputs``."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.grids import make_grid

from gridfoam.core.fields import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.field_names import FieldName, K
from gridfoam.physics.turbulence.interfaces import NutInputs
from gridfoam.utils.dimensions import (
    DimensionMismatchError,
    dimless,
    dimTurbulentKineticEnergy,
    dimViscosity,
)

DTYPE = torch.float64


def _inputs(
    grid: IGrid,
    *,
    k: CellField | None = None,
    gradient: torch.Tensor | None = None,
    delta: torch.Tensor | None = None,
) -> NutInputs:
    nu = CellField.uniform(grid, 1e-3, dimViscosity, name=FieldName("nu"))
    transported = {} if k is None else {K: k}
    return NutInputs(nu, transported, gradient=gradient, delta=delta)


def _k(grid: IGrid) -> CellField:
    return CellField.uniform(grid, 0.5, dimTurbulentKineticEnergy, name=K)


class TestErrorHandling:
    def test_missing_transported_field_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="requires k"):
            _inputs(make_grid()).field(K, dimTurbulentKineticEnergy)

    def test_transported_field_of_another_dimension_is_rejected(self) -> None:
        grid = make_grid()
        inputs = _inputs(grid, k=_k(grid).with_dimension(dimless))
        with pytest.raises(DimensionMismatchError, match="k"):
            inputs.field(K, dimTurbulentKineticEnergy)

    def test_missing_velocity_gradient_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="requires grad"):
            _inputs(make_grid()).require_gradient()

    @pytest.mark.parametrize("size", [1, 15, 17])
    @pytest.mark.untyped_input
    def test_filter_width_without_one_value_per_cell_is_rejected(
        self, size: int
    ) -> None:
        inputs = _inputs(make_grid(), delta=torch.ones(size, dtype=DTYPE))
        with pytest.raises(ValueError, match="delta must have one value"):
            inputs.filter_width()


class TestNumerics:
    def test_stored_transported_field_is_returned(self) -> None:
        grid = make_grid()
        k = _k(grid)
        assert _inputs(grid, k=k).field(K, dimTurbulentKineticEnergy) is k

    def test_filter_width_defaults_to_the_cube_root_of_the_volume(
        self,
    ) -> None:
        grid = make_grid()
        torch.testing.assert_close(
            _inputs(grid).filter_width(), grid.cell_volumes ** (1.0 / 3.0)
        )

    def test_supplied_filter_width_is_cast_to_the_viscosity_dtype(
        self,
    ) -> None:
        grid = make_grid()
        delta = torch.full((grid.num_cells,), 0.2, dtype=torch.float32)
        width = _inputs(grid, delta=delta).filter_width()
        assert width.dtype == DTYPE
        torch.testing.assert_close(
            width, torch.full((grid.num_cells,), 0.2, dtype=DTYPE)
        )
