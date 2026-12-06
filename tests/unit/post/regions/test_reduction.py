"""Volume-weighted reductions over selected cells."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid, refined_grid
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.field_names import FieldName
from gridfoam.post.regions import (
    BoxRegion,
    CellSelection,
    region_integral,
    region_max,
    region_mean,
    region_min,
)
from gridfoam.utils.dimensions import dimless

type Reduction = Callable[..., Tensor]

REDUCTIONS = [region_mean, region_integral, region_min, region_max]
NAMES = ["mean", "integral", "min", "max"]


def _everything(grid: IGrid) -> CellSelection:
    return CellSelection(grid, torch.ones(grid.num_cells, dtype=torch.bool))


def _ramp(grid: IGrid) -> CellField:
    """Scalar equal to the cell-centre x coordinate."""
    return CellField(
        grid, grid.cell_centers[:, 0].clone(), dimless, name=FieldName("x")
    )


def _vector(grid: IGrid) -> CellField:
    """``(x, -2 y, 0)`` per cell."""
    centers = grid.cell_centers
    data = torch.stack(
        [centers[:, 0], -2.0 * centers[:, 1], torch.zeros_like(centers[:, 0])],
        dim=1,
    )
    return CellField(grid, data, dimless, name=FieldName("v"))


class TestErrorHandling:
    """Inconsistent vector options are rejected.

    Every reduction reads values through one shared helper, so its option
    checks are exercised once through ``region_mean``; the grid check
    belongs to ``CellSelection.values``.
    """

    def test_component_and_magnitude_together_raise(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        with pytest.raises(ValueError, match="either component or magnitude"):
            region_mean(
                _vector(cartesian_grid),
                _everything(cartesian_grid),
                component=0,
                magnitude=True,
            )

    @pytest.mark.parametrize(
        ("component", "magnitude"),
        [(0, False), (None, True)],
        ids=["component", "magnitude"],
    )
    def test_vector_options_on_scalar_field_raise(
        self,
        cartesian_grid: AxisProjectedGrid,
        component: int | None,
        magnitude: bool,
    ) -> None:
        with pytest.raises(ValueError, match="require a vector"):
            region_mean(
                _ramp(cartesian_grid),
                _everything(cartesian_grid),
                component=component,
                magnitude=magnitude,
            )

    @pytest.mark.parametrize(
        "component", [3, -1, 7, True], ids=["3", "-1", "7", "bool"]
    )
    def test_component_outside_vector_raises(
        self, cartesian_grid: AxisProjectedGrid, component: int
    ) -> None:
        """A boolean is rejected rather than read as index 0 or 1."""
        with pytest.raises(ValueError, match="outside the vector"):
            region_mean(
                _vector(cartesian_grid),
                _everything(cartesian_grid),
                component=component,
            )


class TestNumerics:
    """Reductions agree with hand-computed weighted sums and keep gradients."""

    def test_integral_of_one_is_the_selected_volume(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = CellField.uniform(
            cartesian_grid, 1.0, dimless, name=FieldName("c")
        )
        integral = region_integral(field, _everything(cartesian_grid))
        assert float(integral) == pytest.approx(0.1)

    def test_mean_is_volume_weighted(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        volumes = cartesian_grid.cell_volumes
        values = cartesian_grid.cell_centers[:, 0]
        expected = float((values * volumes).sum() / volumes.sum())
        mean = region_mean(_ramp(cartesian_grid), _everything(cartesian_grid))
        assert float(mean) == pytest.approx(expected)

    def test_refined_ramp_mean_is_half_unlike_arithmetic_mean(self) -> None:
        grid = refined_grid()
        field = _ramp(grid)
        weighted = float(region_mean(field, _everything(grid)))
        assert weighted == pytest.approx(0.5)
        assert float(field.data.mean()) != pytest.approx(weighted)

    def test_integral_of_x_ramp_matches_analytic(self) -> None:
        grid = make_grid()
        # integral of x over the 1 x 1 x 0.1 box is 0.05.
        integral = region_integral(_ramp(grid), _everything(grid))
        assert float(integral) == pytest.approx(0.05)

    def test_min_and_max_are_cell_extrema(self) -> None:
        grid = make_grid()
        selection = _everything(grid)
        assert float(region_min(_ramp(grid), selection)) == pytest.approx(0.125)
        assert float(region_max(_ramp(grid), selection)) == pytest.approx(0.875)

    def test_reductions_cover_only_selected_cells(self) -> None:
        grid = make_grid()
        selection = BoxRegion((0.5, 0.0, 0.0), (1.0, 1.0, 0.1)).select(grid)
        field = _ramp(grid)
        assert float(region_min(field, selection)) == pytest.approx(0.625)
        assert float(region_mean(field, selection)) == pytest.approx(0.75)
        assert float(region_integral(field, selection)) == pytest.approx(
            0.75 * 0.05
        )

    @pytest.mark.parametrize("reduce", REDUCTIONS, ids=NAMES)
    def test_vector_reduction_keeps_component_axis(
        self, reduce: Reduction
    ) -> None:
        grid = make_grid()
        assert tuple(reduce(_vector(grid), _everything(grid)).shape) == (3,)

    @pytest.mark.parametrize(
        ("component", "mean"), [(0, 0.5), (1, -1.0), (2, 0.0)]
    )
    def test_component_option_reduces_one_axis(
        self, component: int, mean: float
    ) -> None:
        grid = make_grid()
        result = region_mean(
            _vector(grid), _everything(grid), component=component
        )
        assert result.shape == ()
        assert float(result) == pytest.approx(mean)

    def test_magnitude_average_is_not_magnitude_of_mean(self) -> None:
        grid = make_grid()
        data = torch.zeros(16, 3, dtype=grid.dtype)
        data[::2, 0], data[1::2, 0] = 1.0, -1.0
        field = CellField(grid, data, dimless, name=FieldName("v"))
        selection = _everything(grid)
        assert float(region_mean(field, selection, magnitude=True)) == (
            pytest.approx(1.0)
        )
        assert float(region_mean(field, selection, component=0)) == (
            pytest.approx(0.0, abs=1e-12)
        )

    @pytest.mark.parametrize(
        ("reduce", "x"), [(region_min, 0.125), (region_max, 0.875)]
    )
    def test_magnitude_extrema_use_vector_norm(
        self, reduce: Reduction, x: float
    ) -> None:
        grid = make_grid()
        data = torch.zeros(16, 3, dtype=grid.dtype)
        data[:, 0] = grid.cell_centers[:, 0]
        data[:, 2] = grid.cell_centers[:, 0]
        field = CellField(grid, data, dimless, name=FieldName("v"))
        value = float(reduce(field, _everything(grid), magnitude=True))
        assert value == pytest.approx(x * 2**0.5)

    def test_result_dtype_follows_the_field(self) -> None:
        grid = make_grid(dtype=torch.float32)
        result = region_mean(_ramp(grid), _everything(grid))
        assert result.dtype == torch.float32

    def test_mean_gradient_is_the_volume_fraction(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        grid = cartesian_grid
        data = torch.ones(grid.num_cells, dtype=grid.dtype, requires_grad=True)
        field = CellField(grid, data, dimless, name=FieldName("s"))
        region_mean(field, _everything(grid)).backward()
        expected = grid.cell_volumes / grid.cell_volumes.sum()
        torch.testing.assert_close(data.grad, expected)

    def test_integral_gradient_is_the_cell_volume(self) -> None:
        grid = make_grid()
        data = torch.ones(16, dtype=grid.dtype, requires_grad=True)
        field = CellField(grid, data, dimless, name=FieldName("s"))
        region_integral(field, _everything(grid)).backward()
        torch.testing.assert_close(data.grad, grid.cell_volumes)

    def test_max_gradient_goes_to_the_maximum_only(self) -> None:
        grid = make_grid()
        values = torch.arange(16, dtype=grid.dtype, requires_grad=True)
        field = CellField(grid, values, dimless, name=FieldName("s"))
        region_max(field, _everything(grid)).backward()
        assert values.grad is not None
        assert values.grad.tolist() == [0.0] * 15 + [1.0]

    def test_tied_minima_share_the_gradient(self) -> None:
        grid = make_grid()
        values = torch.ones(16, dtype=grid.dtype, requires_grad=True)
        field = CellField(grid, values, dimless, name=FieldName("s"))
        region_min(field, _everything(grid)).backward()
        assert values.grad is not None
        torch.testing.assert_close(
            values.grad, torch.full((16,), 1.0 / 16, dtype=grid.dtype)
        )

    @pytest.mark.gpu
    @pytest.mark.parametrize("reduce", REDUCTIONS, ids=NAMES)
    def test_reduction_matches_cuda(self, reduce: Reduction) -> None:
        def run(grid: IGrid) -> Tensor:
            return reduce(_vector(grid), _everything(grid))

        assert_matches_cuda(run, make_grid())
