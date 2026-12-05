"""Term weights split each turbulence equation without a remainder."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
import torch
from pydantic import TypeAdapter
from tests.helpers.term_weights import assert_weights_partition, unit_weights

from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.conditions.wall import (
    EpsilonWallFunctionBC,
    KqRWallFunctionBC,
    OmegaWallFunctionBC,
)
from gridfoam.equation.context import SolverContext, TimeLevel
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.config.property import TurbulenceConfig
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import EPSILON, NU_TILDA, OMEGA, FieldName, K
from gridfoam.physics.turbulence.factory import make_turbulence
from gridfoam.physics.turbulence.registry import closure_of
from gridfoam.physics.turbulence.state import TurbulenceState, store_old_time
from gridfoam.utils.dimensions import (
    PhlowerDimensionTensor,
    dimSpecificDissipationRate,
    dimTurbulentDissipationRate,
    dimTurbulentKineticEnergy,
    dimViscosity,
)

if TYPE_CHECKING:
    from tests.unit.physics.turbulence.conftest import ShearFlow

ADAPTER: TypeAdapter[TurbulenceConfig] = TypeAdapter(TurbulenceConfig)
DISTANCE, RATE = 0.1, 2.0

# Uniform level, dimension and lower-wall condition of each field
# (``None`` keeps zero gradient).
FIELDS: dict[
    FieldName,
    tuple[float, PhlowerDimensionTensor, BoundaryCondition | None],
] = {
    K: (1e-2, dimTurbulentKineticEnergy, KqRWallFunctionBC()),
    EPSILON: (1e-2, dimTurbulentDissipationRate, EpsilonWallFunctionBC()),
    OMEGA: (10.0, dimSpecificDissipationRate, OmegaWallFunctionBC()),
    NU_TILDA: (5e-3, dimViscosity, None),
}
CASES = [
    pytest.param(config, equation, id=f"{model}-{equation}")
    for model in ("kEpsilon", "realizableKE", "kOmegaSST", "SpalartAllmaras")
    for config in [
        ADAPTER.validate_python({"simulationType": "RAS", "model": model})
    ]
    for equation in closure_of(config).info.terms
]


@pytest.fixture
def state(
    flow: ShearFlow,
    schemes: FvDiscretization,
    config: TurbulenceConfig,
    dt: float | None,
) -> TurbulenceState:
    """Non-uniform transported fields with wall functions on ``y-``."""
    centres = flow.grid.cell_centers
    shape = 1.0 + 0.3 * torch.sin(2.0 * math.pi * centres[:, 0]) * torch.cos(
        math.pi * centres[:, 1]
    )
    fields = {}
    for name in closure_of(config).info.transported:
        level, dimension, wall = FIELDS[name]
        special: dict[PatchName, BoundaryCondition] | None = (
            None if wall is None else {Patch.Y_MINUS: wall}
        )
        uniform = flow.scalar(
            name, level, dimension, special, corrected=wall is None
        )
        fields[name] = uniform.with_data(level * shape)
    state = TurbulenceState(
        nu=flow.nu(),
        transported=fields,
        wall_distance=torch.full(
            (flow.grid.num_cells,), DISTANCE, dtype=torch.float64
        ),
    )
    return state if dt is None else store_old_time(state, dt, schemes)


class TestNumerics:
    @pytest.mark.parametrize(("config", "equation"), CASES)
    def test_sensitivities_of_one_equation_sum_to_zero(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        relaxed_solution: SolverProvider,
        config: TurbulenceConfig,
        equation: EquationName,
        state: TurbulenceState,
        dt: float | None,
    ) -> None:
        weights = unit_weights(
            equation, closure_of(config).info.terms[equation]
        )
        context = SolverContext(schemes, relaxed_solution, weights)
        out = make_turbulence(config, context).correct(
            flow.velocity(RATE), flow.phi(0.05), state, time=TimeLevel(dt)
        )
        assert_weights_partition(
            weights, (field.data for field in out.transported.values())
        )
