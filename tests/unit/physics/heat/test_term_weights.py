"""Term weights split the heat equations without a remainder."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from tests.helpers.fields import uniform_viscosity
from tests.helpers.grids import make_grid
from tests.helpers.term_weights import (
    assert_weights_partition,
    unit_weights,
)

from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.equation.context import TimeLevel
from gridfoam.equation.interfaces import IEquation
from gridfoam.equation.weighted import WeightedEquation
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.config.property import BoussinesqConfig, RadiationConfig
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.field_names import FieldName
from gridfoam.physics.heat.radiation import (
    RadiationEquation,
    create_radiation_state,
)
from gridfoam.physics.heat.temperature import TemperatureEquation
from gridfoam.utils.dimensions import (
    dimTemperature,
    dimViscosity,
    dimVolumetricFlux,
)

RADIATION = RadiationConfig.model_validate(
    {"model": "P1", "a": 1.0, "e": 1.0, "sigma": 1e-8}
)
HEAT = BoussinesqConfig.model_validate(
    {"beta": 0.01, "TRef": 300.0, "Pr": 0.7, "Prt": 0.85, "g": (0, -9.81, 0)}
)

type Build = Callable[
    [FvDiscretization, IGrid, CellField],
    tuple[IEquation, CellField],
]


@pytest.fixture
def grid() -> IGrid:
    return make_grid()


@pytest.fixture
def temperature(grid: IGrid) -> CellField:
    """Non-uniform ``T`` with fixed values on the ``y`` walls."""
    centres = grid.cell_centers
    data = 300.0 + 10.0 * centres[:, 1] + 2.0 * torch.sin(6.0 * centres[:, 0])
    walls: dict[PatchName, BoundaryCondition] = {
        Patch.Y_MINUS: DirichletBC(torch.tensor(300.0, dtype=torch.float64)),
        Patch.Y_PLUS: DirichletBC(torch.tensor(310.0, dtype=torch.float64)),
    }
    conditions = {
        name: EmptyBC()
        if name in (Patch.Z_MINUS, Patch.Z_PLUS)
        else walls.get(name, ZeroGradientBC())
        for name in grid.patches
    }
    return correct_boundary(
        CellField(
            grid, data, dimTemperature, name=FieldName("T")
        ).with_boundary_conditions(conditions)
    )


def _phi(grid: IGrid, value: float) -> FaceField:
    return FaceField.filled(
        grid, dimVolumetricFlux, value, name=FieldName("phi")
    )


def _temperature_equation(
    schemes: FvDiscretization,
    grid: IGrid,
    temperature: CellField,
) -> tuple[IEquation, CellField]:
    """Convection, turbulent diffusion and the P1 radiation source."""
    equation = TemperatureEquation(
        schemes,
        _phi(grid, 0.05),
        uniform_viscosity(grid, 1e-2),
        CellField.uniform(grid, 1e-3, dimViscosity, name=FieldName("nut")),
        HEAT,
        radiation=create_radiation_state(grid, RADIATION),
    )
    return equation, temperature


def _radiation_equation(
    schemes: FvDiscretization,
    grid: IGrid,
    temperature: CellField,
) -> tuple[IEquation, CellField]:
    """P1 incident radiation driven by ``T``."""
    equation = RadiationEquation(
        RADIATION, temperature, _phi(grid, 0.0), schemes
    )
    state = create_radiation_state(grid, RADIATION)
    assert state is not None
    return equation, state.G


class TestNumerics:
    @pytest.mark.parametrize(
        "build",
        [_temperature_equation, _radiation_equation],
        ids=["temperature", "radiation"],
    )
    def test_sensitivities_of_one_equation_sum_to_zero(
        self,
        schemes: FvDiscretization,
        relaxed_solution: SolverProvider,
        grid: IGrid,
        temperature: CellField,
        build: Build,
        dt: float | None,
    ) -> None:
        equation, field = build(schemes, grid, temperature)
        names = equation.assemble(
            equation.correct(field.store_old_time(1.0)), TimeLevel(1.0)
        )
        weights = unit_weights(equation.name, names)
        if dt is not None:
            field = field.store_old_time(dt)
        solved = (
            WeightedEquation(equation, weights)
            .solve(field, relaxed_solution, time=TimeLevel(dt))
            .field
        )
        assert_weights_partition(weights, [solved.data])
