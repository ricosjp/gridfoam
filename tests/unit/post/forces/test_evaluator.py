"""Force evaluation on selected patches with checked inputs."""

from __future__ import annotations

import math

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.meta.config import ForceCoeffConfig
from gridfoam.meta.config.fvschemes import FvSchemesConfig
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.field_names import NU_EFF, PRESSURE, VELOCITY
from gridfoam.post.forces import ForceEvaluator
from gridfoam.post.forces.evaluator import COEFFICIENT_COLUMNS
from gridfoam.utils.dimensions import (
    DimensionMismatchError,
    PhlowerDimensionTensor,
    dimKinematicPressure,
    dimless,
    dimVelocity,
    dimViscosity,
)

RHO, U_REF, A_REF, L_REF, NU, SHEAR = 2.0, 2.0, 0.5, 3.0, 0.1, 0.5
SCHEME = FvDiscretization(
    FvSchemesConfig.model_validate({"gradSchemes": {"default": "Gauss linear"}})
)


def _config(**overrides: object) -> ForceCoeffConfig:
    data: dict[str, object] = {
        "local_coord": {
            "drag_dir": [1.0, 0.0, 0.0],
            "lift_dir": [0.0, 0.0, 1.0],
            "center_of_rotation": [0.0, 0.0, 0.0],
        },
        "patches": [str(name) for name in Patch],
        "rho": RHO,
        "magUInf": U_REF,
        "Aref": A_REF,
        "lRef": L_REF,
    }
    data.update(overrides)
    return ForceCoeffConfig.model_validate(data)


def _conditions(grid: IGrid) -> dict[PatchName, EmptyBC | ZeroGradientBC]:
    return {
        name: (
            EmptyBC()
            if all(block.Sf.abs().sum() == 0 for block in blocks)
            else ZeroGradientBC()
        )
        for name, blocks in grid.patches.items()
    }


def _pressure(
    grid: IGrid, *, dimension: PhlowerDimensionTensor = dimKinematicPressure
) -> CellField:
    field = CellField(
        grid, grid.cell_centers[:, 0].clone(), dimension, name=PRESSURE
    )
    return correct_boundary(field.with_boundary_conditions(_conditions(grid)))


def _velocity(grid: IGrid) -> CellField:
    conditions: dict[PatchName, EmptyBC | ZeroGradientBC | DirichletBC] = {}
    for name, base in _conditions(grid).items():
        if name in (Patch.Y_MINUS, Patch.Y_PLUS):
            wall = 0.0 if name == Patch.Y_MINUS else 1.0
            value = torch.tensor(
                [SHEAR * wall, 0.0, 0.0],
                dtype=grid.dtype,
                device=grid.device,
            )
            conditions[name] = DirichletBC(value)
        else:
            conditions[name] = base
    data = torch.zeros(grid.num_cells, 3, dtype=grid.dtype, device=grid.device)
    data[:, 0] = SHEAR * grid.cell_centers[:, 1]
    field = CellField(grid, data, dimVelocity, name=VELOCITY)
    return correct_boundary(field.with_boundary_conditions(conditions))


def _viscosity(grid: IGrid) -> CellField:
    return CellField.uniform(grid, NU, dimViscosity, name=NU_EFF)


@pytest.fixture
def grid() -> AxisProjectedGrid:
    return make_grid()


def _evaluate(
    grid: IGrid, config: ForceCoeffConfig | None = None, time: float = 0.0
) -> tuple[Tensor, Tensor, dict[str, float]]:
    evaluator = ForceEvaluator(grid, config or _config(), SCHEME)
    result = evaluator.evaluate(
        _pressure(grid), _velocity(grid), _viscosity(grid), time=time
    )
    coefficients = {
        name: float(getattr(result.coefficients, name))
        for name in COEFFICIENT_COLUMNS
    }
    return result.loads.force, result.loads.moment, coefficients


class TestErrorHandling:
    """Bad selections, references and fields are rejected."""

    def test_empty_patch_selection(self, grid: AxisProjectedGrid) -> None:
        with pytest.raises(ValueError, match="at least one patch"):
            ForceEvaluator(grid, _config(patches=[]), SCHEME)

    def test_unmatched_pattern_is_rejected(
        self, grid: AxisProjectedGrid
    ) -> None:
        with pytest.raises(ValueError, match="matched no mesh patches"):
            ForceEvaluator(grid, _config(patches=["re:wing.*"]), SCHEME)

    def test_nonfinite_center(self, grid: AxisProjectedGrid) -> None:
        coord = {
            "drag_dir": [1.0, 0.0, 0.0],
            "lift_dir": [0.0, 0.0, 1.0],
            "center_of_rotation": [math.nan, 0.0, 0.0],
        }
        with pytest.raises(ValueError, match="center_of_rotation"):
            ForceEvaluator(grid, _config(local_coord=coord), SCHEME)

    def test_parallel_directions(self, grid: AxisProjectedGrid) -> None:
        coord = {
            "drag_dir": [1.0, 0.0, 0.0],
            "lift_dir": [2.0, 0.0, 0.0],
            "center_of_rotation": [0.0, 0.0, 0.0],
        }
        with pytest.raises(ValueError, match="independent"):
            ForceEvaluator(grid, _config(local_coord=coord), SCHEME)

    @pytest.mark.parametrize("time", [math.nan, math.inf])
    def test_nonfinite_time(self, grid: AxisProjectedGrid, time: float) -> None:
        evaluator = ForceEvaluator(grid, _config(), SCHEME)
        with pytest.raises(ValueError, match="time must be finite"):
            evaluator.evaluate(
                _pressure(grid),
                _velocity(grid),
                _viscosity(grid),
                time=time,
            )

    def test_field_on_another_grid(self, grid: AxisProjectedGrid) -> None:
        other = make_grid()
        evaluator = ForceEvaluator(grid, _config(), SCHEME)
        with pytest.raises(ValueError, match="wrong grid or shape"):
            evaluator.evaluate(
                _pressure(other),
                _velocity(grid),
                _viscosity(grid),
                time=0.0,
            )

    def test_scalar_velocity(self, grid: AxisProjectedGrid) -> None:
        evaluator = ForceEvaluator(grid, _config(), SCHEME)
        scalar = CellField.uniform(grid, 1.0, dimVelocity, name=VELOCITY)
        with pytest.raises(ValueError, match="wrong grid or shape"):
            evaluator.evaluate(
                _pressure(grid), scalar, _viscosity(grid), time=0.0
            )

    @pytest.mark.parametrize("which", ["pressure", "viscosity"])
    def test_wrong_dimension(self, grid: AxisProjectedGrid, which: str) -> None:
        evaluator = ForceEvaluator(grid, _config(), SCHEME)
        pressure = _pressure(
            grid,
            dimension=dimless if which == "pressure" else dimKinematicPressure,
        )
        viscosity = CellField.uniform(
            grid,
            NU,
            dimless if which == "viscosity" else dimViscosity,
            name=NU_EFF,
        )
        with pytest.raises(DimensionMismatchError):
            evaluator.evaluate(pressure, _velocity(grid), viscosity, time=0.0)


class TestNumerics:
    """Coefficients divide dimensional loads by the reference scales."""

    def test_reference_scales(self, grid: AxisProjectedGrid) -> None:
        evaluator = ForceEvaluator(grid, _config(), SCHEME)
        assert evaluator.force_scale == pytest.approx(
            0.5 * RHO * U_REF**2 * A_REF
        )
        assert evaluator.moment_scale == pytest.approx(
            0.5 * RHO * U_REF**2 * A_REF * L_REF
        )

    def test_drag_coefficient_from_pressure_ramp(
        self, grid: AxisProjectedGrid
    ) -> None:
        force, _, coefficients = _evaluate(
            grid, _config(patches=["domain:xMinus", "domain:xPlus"])
        )
        # rho * (0.875 - 0.125) * 0.1 on the two x faces.
        assert float(force[0]) == pytest.approx(RHO * 0.75 * 0.1)
        assert coefficients["Cd"] == pytest.approx(
            float(force[0]) / (0.5 * RHO * U_REF**2 * A_REF)
        )

    def test_patch_subset_only_integrates_selected_faces(
        self, grid: AxisProjectedGrid
    ) -> None:
        force, _, _ = _evaluate(grid, _config(patches=["domain:yPlus"]))
        assert float(force[0]) == pytest.approx(-RHO * NU * SHEAR * 0.1)
        assert float(force[1]) == pytest.approx(RHO * 0.05)

    def test_repeated_patches_count_once(self, grid: AxisProjectedGrid) -> None:
        once = _evaluate(grid, _config(patches=["domain:yPlus"]))[0]
        twice = _evaluate(
            grid, _config(patches=["domain:yPlus", "domain:yPlus"])
        )[0]
        torch.testing.assert_close(twice, once)

    def test_force_follows_the_drag_direction(
        self, grid: AxisProjectedGrid
    ) -> None:
        coord = {
            "drag_dir": [0.0, 1.0, 0.0],
            "lift_dir": [0.0, 0.0, 1.0],
            "center_of_rotation": [0.0, 0.0, 0.0],
        }
        config = _config(patches=["domain:yPlus"], local_coord=coord)
        force, _, coefficients = _evaluate(grid, config)
        assert coefficients["Cd"] == pytest.approx(
            float(force[1]) / (0.5 * RHO * U_REF**2 * A_REF)
        )
        assert coefficients["Cs"] == pytest.approx(
            -float(force[0]) / (0.5 * RHO * U_REF**2 * A_REF)
        )

    def test_moment_coefficients_use_the_length_scale(
        self, grid: AxisProjectedGrid
    ) -> None:
        _, moment, coefficients = _evaluate(
            grid, _config(patches=["domain:yPlus"])
        )
        scale = 0.5 * RHO * U_REF**2 * A_REF * L_REF
        assert coefficients["CmRoll"] == pytest.approx(float(moment[0]) / scale)
        assert coefficients["CmPitch"] == pytest.approx(
            float(moment[1]) / scale
        )
        assert coefficients["CmYaw"] == pytest.approx(float(moment[2]) / scale)

    def test_center_of_rotation_changes_moment_not_force(
        self, grid: AxisProjectedGrid
    ) -> None:
        shifted = {
            "drag_dir": [1.0, 0.0, 0.0],
            "lift_dir": [0.0, 0.0, 1.0],
            "center_of_rotation": [0.5, 0.5, 0.05],
        }
        base_force, base_moment, _ = _evaluate(grid)
        force, moment, _ = _evaluate(grid, _config(local_coord=shifted))
        torch.testing.assert_close(force, base_force)
        assert float(moment.abs().max()) == pytest.approx(0.0, abs=1e-13)
        assert float(base_moment.abs().max()) > 0.0

    def test_result_row_lists_time_then_coefficients(
        self, grid: AxisProjectedGrid
    ) -> None:
        evaluator = ForceEvaluator(grid, _config(), SCHEME)
        result = evaluator.evaluate(
            _pressure(grid), _velocity(grid), _viscosity(grid), time=1.5
        )
        row = result.csv_row()
        assert row[0] == 1.5
        assert len(row) == 1 + len(COEFFICIENT_COLUMNS)
        assert row[1:] == pytest.approx(
            [
                float(getattr(result.coefficients, name))
                for name in COEFFICIENT_COLUMNS
            ]
        )

    def test_gradient_reaches_pressure(self, grid: AxisProjectedGrid) -> None:
        values = grid.cell_centers[:, 0].clone().requires_grad_()
        field = CellField(grid, values, dimKinematicPressure, name=PRESSURE)
        pressure = correct_boundary(
            field.with_boundary_conditions(_conditions(grid))
        )
        evaluator = ForceEvaluator(grid, _config(), SCHEME)
        result = evaluator.evaluate(
            pressure, _velocity(grid), _viscosity(grid), time=0.0
        )
        result.coefficients.Cd.backward()
        assert values.grad is not None
        assert float(values.grad.abs().sum()) > 0.0

    @pytest.mark.gpu
    def test_matches_cuda(self) -> None:
        def run(grid: IGrid) -> Tensor:
            force, moment, _ = _evaluate(grid)
            return torch.cat([force, moment])

        assert_matches_cuda(run, make_grid())
