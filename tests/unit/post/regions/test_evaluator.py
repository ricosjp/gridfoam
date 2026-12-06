"""Named region queries bound to a grid."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config.regions import RegionStatisticsConfig
from gridfoam.meta.field_names import PRESSURE, VELOCITY, FieldName
from gridfoam.post.regions import (
    BoxRegion,
    RegionEvaluator,
    region_integral,
    region_max,
    region_mean,
    region_min,
)
from gridfoam.utils.dimensions import dimKinematicPressure, dimVelocity

LEFT = {"lower": [0.0, 0.0, 0.0], "upper": [0.5, 1.0, 0.1]}
RIGHT = {"lower": [0.5, 0.0, 0.0], "upper": [1.0, 1.0, 0.1]}
NOWHERE = {"lower": [2.0, 2.0, 2.0], "upper": [3.0, 3.0, 3.0]}


def _config(**queries: dict[str, object]) -> RegionStatisticsConfig:
    return RegionStatisticsConfig.model_validate({"queries": queries})


def _fields(grid: IGrid) -> dict[FieldName, CellField]:
    centers = grid.cell_centers
    velocity = torch.stack(
        [centers[:, 0], centers[:, 1], torch.zeros_like(centers[:, 0])], dim=1
    )
    return {
        PRESSURE: CellField(
            grid, centers[:, 0].clone(), dimKinematicPressure, name=PRESSURE
        ),
        VELOCITY: CellField(grid, velocity, dimVelocity, name=VELOCITY),
    }


@pytest.fixture
def grid() -> AxisProjectedGrid:
    return make_grid()


class TestErrorHandling:
    """Failures name the offending query."""

    def test_region_without_cells(self, grid: AxisProjectedGrid) -> None:
        config = _config(far={"field": "p", "region": NOWHERE})
        with pytest.raises(
            ValueError, match=r"regionStatistics\.far: .*no cell"
        ):
            RegionEvaluator(grid, config)

    def test_unknown_named_region(self, grid: AxisProjectedGrid) -> None:
        config = _config(q={"field": "p", "region": "sphere"})
        with pytest.raises(
            ValueError, match=r"regionStatistics\.q: unknown region 'sphere'"
        ):
            RegionEvaluator(grid, config)

    def test_unknown_field(self, grid: AxisProjectedGrid) -> None:
        evaluator = RegionEvaluator(
            grid, _config(t={"field": "T", "region": LEFT})
        )
        with pytest.raises(
            ValueError, match=r"regionStatistics\.t: unknown field 'T'"
        ):
            evaluator.evaluate(_fields(grid))

    def test_reduction_error_is_attributed(
        self, grid: AxisProjectedGrid
    ) -> None:
        evaluator = RegionEvaluator(
            grid,
            _config(bad={"field": "p", "region": LEFT, "component": 0}),
        )
        with pytest.raises(
            ValueError, match=r"regionStatistics\.bad: .*vector field"
        ):
            evaluator.evaluate(_fields(grid))

    def test_component_outside_vector_is_attributed(
        self, grid: AxisProjectedGrid
    ) -> None:
        evaluator = RegionEvaluator(
            grid,
            _config(bad={"field": "U", "region": LEFT, "component": 5}),
        )
        with pytest.raises(ValueError, match=r"regionStatistics\.bad"):
            evaluator.evaluate(_fields(grid))

    def test_field_from_another_grid(self, grid: AxisProjectedGrid) -> None:
        evaluator = RegionEvaluator(
            grid, _config(p={"field": "p", "region": LEFT})
        )
        with pytest.raises(ValueError, match="different grid"):
            evaluator.evaluate(_fields(make_grid()))

    def test_invalid_declarations_are_rejected_by_the_config(self) -> None:
        with pytest.raises(ValueError, match="component or magnitude"):
            _config(
                bad={
                    "field": "U",
                    "region": LEFT,
                    "component": 0,
                    "magnitude": True,
                }
            )


class TestNumerics:
    """Queries share coinciding boxes and reduce the supplied field."""

    def test_named_region_matches_its_box(
        self, grid: AxisProjectedGrid
    ) -> None:
        """A query may name a Python region instead of giving a box."""
        left = BoxRegion((0.0, 0.0, 0.0), (0.5, 1.0, 0.1))
        evaluator = RegionEvaluator(
            grid,
            _config(
                named={"field": "p", "region": "left"},
                boxed={"field": "p", "region": LEFT},
            ),
            {"left": left},
        )
        results = evaluator.evaluate(_fields(grid))
        torch.testing.assert_close(results["named"], results["boxed"])

    def test_identical_boxes_share_one_selection(
        self, grid: AxisProjectedGrid
    ) -> None:
        evaluator = RegionEvaluator(
            grid,
            _config(
                a={"field": "p", "region": LEFT},
                b={"field": "p", "region": LEFT, "operation": "max"},
                c={"field": "p", "region": RIGHT},
            ),
        )
        assert evaluator.selections["a"] is evaluator.selections["b"]
        assert evaluator.selections["a"] is not evaluator.selections["c"]

    def test_selection_matches_box_region(
        self, grid: AxisProjectedGrid
    ) -> None:
        evaluator = RegionEvaluator(
            grid, _config(a={"field": "p", "region": RIGHT})
        )
        expected = BoxRegion((0.5, 0.0, 0.0), (1.0, 1.0, 0.1)).select(grid)
        torch.testing.assert_close(
            evaluator.selections["a"].indices, expected.indices
        )

    @pytest.mark.parametrize(
        ("operation", "expected"),
        [
            ("mean", 0.25),
            ("min", 0.125),
            ("max", 0.375),
            ("integral", 0.25 * 0.05),
        ],
    )
    def test_operation_on_left_half(
        self,
        grid: AxisProjectedGrid,
        operation: str,
        expected: float,
    ) -> None:
        evaluator = RegionEvaluator(
            grid,
            _config(q={"field": "p", "region": LEFT, "operation": operation}),
        )
        assert float(evaluator.evaluate(_fields(grid))["q"]) == pytest.approx(
            expected
        )

    def test_default_operation_is_the_mean(
        self, grid: AxisProjectedGrid
    ) -> None:
        evaluator = RegionEvaluator(
            grid, _config(q={"field": "p", "region": RIGHT})
        )
        assert float(evaluator.evaluate(_fields(grid))["q"]) == pytest.approx(
            0.75
        )

    @pytest.mark.parametrize(
        ("options", "expected"),
        [
            ({"component": 0}, 0.25),
            ({"component": 1}, 0.5),
            ({"magnitude": True}, None),
        ],
        ids=["x", "y", "magnitude"],
    )
    def test_vector_options(
        self,
        grid: AxisProjectedGrid,
        options: dict[str, object],
        expected: float | None,
    ) -> None:
        evaluator = RegionEvaluator(
            grid, _config(q={"field": "U", "region": LEFT, **options})
        )
        fields = _fields(grid)
        value = evaluator.evaluate(fields)["q"]
        if expected is None:
            direct = region_mean(
                fields[VELOCITY], evaluator.selections["q"], magnitude=True
            )
            torch.testing.assert_close(value, direct)
        else:
            assert float(value) == pytest.approx(expected)

    def test_all_queries_are_returned_by_name(
        self, grid: AxisProjectedGrid
    ) -> None:
        evaluator = RegionEvaluator(
            grid,
            _config(
                left_p={"field": "p", "region": LEFT},
                right_p={"field": "p", "region": RIGHT},
                flow={"field": "U", "region": LEFT},
            ),
        )
        results = evaluator.evaluate(_fields(grid))
        assert list(results) == ["left_p", "right_p", "flow"]
        assert tuple(results["flow"].shape) == (3,)
        assert results["right_p"] > results["left_p"]

    def test_results_follow_the_supplied_fields(
        self, grid: AxisProjectedGrid
    ) -> None:
        evaluator = RegionEvaluator(
            grid, _config(q={"field": "p", "region": LEFT})
        )
        fields = _fields(grid)
        first = float(evaluator.evaluate(fields)["q"])
        scaled = {
            PRESSURE: fields[PRESSURE].with_data(fields[PRESSURE].data * 3.0)
        }
        assert float(evaluator.evaluate(scaled)["q"]) == pytest.approx(
            3.0 * first
        )

    def test_unused_fields_are_ignored(self, grid: AxisProjectedGrid) -> None:
        evaluator = RegionEvaluator(
            grid, _config(q={"field": "p", "region": LEFT})
        )
        fields = _fields(grid)
        alone = evaluator.evaluate({PRESSURE: fields[PRESSURE]})
        torch.testing.assert_close(alone["q"], evaluator.evaluate(fields)["q"])

    def test_each_operation_matches_the_reduction_function(
        self, grid: AxisProjectedGrid
    ) -> None:
        evaluator = RegionEvaluator(
            grid,
            _config(
                mean={"field": "U", "region": LEFT, "operation": "mean"},
                low={"field": "U", "region": LEFT, "operation": "min"},
                high={"field": "U", "region": LEFT, "operation": "max"},
                total={"field": "U", "region": LEFT, "operation": "integral"},
            ),
        )
        fields = _fields(grid)
        results = evaluator.evaluate(fields)
        selection = evaluator.selections["mean"]
        torch.testing.assert_close(
            results["mean"], region_mean(fields[VELOCITY], selection)
        )
        torch.testing.assert_close(
            results["low"], region_min(fields[VELOCITY], selection)
        )
        torch.testing.assert_close(
            results["high"], region_max(fields[VELOCITY], selection)
        )
        torch.testing.assert_close(
            results["total"], region_integral(fields[VELOCITY], selection)
        )

    def test_gradient_reaches_the_field(self, grid: AxisProjectedGrid) -> None:
        evaluator = RegionEvaluator(
            grid, _config(q={"field": "p", "region": LEFT})
        )
        data = torch.ones(16, dtype=grid.dtype, requires_grad=True)
        field = CellField(grid, data, dimKinematicPressure, name=PRESSURE)
        evaluator.evaluate({PRESSURE: field})["q"].backward()
        assert data.grad is not None
        selected = evaluator.selections["q"].indices
        assert float(data.grad[selected].sum()) == pytest.approx(1.0)
        assert float(data.grad.sum()) == pytest.approx(1.0)

    @pytest.mark.gpu
    def test_matches_cuda(self) -> None:
        def run(grid: IGrid) -> Tensor:
            evaluator = RegionEvaluator(
                grid,
                _config(
                    a={"field": "U", "region": LEFT},
                    b={"field": "p", "region": RIGHT, "operation": "max"},
                ),
            )
            results = evaluator.evaluate(_fields(grid))
            return torch.cat([results["a"], results["b"].reshape(1)])

        assert_matches_cuda(run, make_grid())
