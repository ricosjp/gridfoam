"""Turbulence transport equations: declared terms, solve and weights.

The bounded solve uses a steady ``2 k = 3`` source with no flux or
diffusion. The term-weight check solves every RAS equation through
``make_turbulence``, so it covers the terms each closure assembles.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, override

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
from gridfoam.core.fields import CellField
from gridfoam.equation.context import SolvePass, SolverContext, TimeLevel
from gridfoam.equation.weighted import WeightedEquation
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.config.property import (
    KEpsilonTurbulence,
    RealizableKETurbulence,
    TurbulenceConfig,
)
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import (
    DEPSILON_EFF,
    DK_EFF,
    DNU_TILDA_EFF,
    EPSILON,
    NU_TILDA,
    OMEGA,
    FieldName,
    K,
)
from gridfoam.meta.term_names import TermName
from gridfoam.physics.turbulence._fields import (
    InletOutletBoundary,
    extrapolated,
)
from gridfoam.physics.turbulence.equation import TurbulenceTransportEquation
from gridfoam.physics.turbulence.factory import make_turbulence
from gridfoam.physics.turbulence.interfaces import ISourceTerms
from gridfoam.physics.turbulence.ras.interfaces import EpsilonSourceInputs
from gridfoam.physics.turbulence.ras.k_epsilon import (
    KSourceTerms,
    RealizableEpsilonSources,
    StandardEpsilonSources,
)
from gridfoam.physics.turbulence.ras.spalart_allmaras import (
    NuTildaSourceTerms,
)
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
    from tests.helpers.shear_flow import ShearFlow

ADAPTER: TypeAdapter[TurbulenceConfig] = TypeAdapter(TurbulenceConfig)
STANDARD = ADAPTER.validate_python(
    {"simulationType": "RAS", "model": "kEpsilon"}
)
REALIZABLE = ADAPTER.validate_python(
    {"simulationType": "RAS", "model": "realizableKE"}
)
SPALART = ADAPTER.validate_python(
    {"simulationType": "RAS", "model": "SpalartAllmaras"}
)


def _sources(
    flow: ShearFlow,
) -> dict[str, tuple[ISourceTerms, FieldName, FieldName]]:
    """Each source strategy, its field and diffusivity names."""
    cells = flow.grid.num_cells
    ones = torch.ones(cells, dtype=torch.float64)
    k = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
    epsilon = flow.scalar("epsilon", 1.0, dimTurbulentDissipationRate)
    inputs = EpsilonSourceInputs(
        torch.zeros(cells, 3, 3, dtype=torch.float64), 0 * ones, k, ones, ones
    )
    assert isinstance(STANDARD, KEpsilonTurbulence)
    assert isinstance(REALIZABLE, RealizableKETurbulence)
    return {
        "k": (KSourceTerms(ones, 0 * ones, epsilon), K, DK_EFF),
        "standard": (
            StandardEpsilonSources(STANDARD, inputs),
            EPSILON,
            DEPSILON_EFF,
        ),
        "realizable": (
            RealizableEpsilonSources(REALIZABLE, inputs),
            EPSILON,
            DEPSILON_EFF,
        ),
        "nuTilda": (
            NuTildaSourceTerms(ones, ones, ones, 0 * ones),
            NU_TILDA,
            DNU_TILDA_EFF,
        ),
    }


class _Balance(ISourceTerms):
    """Steady ``2 k = 3`` as a sink and a source."""

    SINK = TermName("sink")
    SOURCE = TermName("source")

    @property
    @override
    def term_names(self) -> frozenset[TermName]:
        return frozenset({self.SINK, self.SOURCE})

    @override
    def terms(self, field: CellField) -> dict[TermName, FvMatrix]:
        zero = FvMatrix.zeros(field.grid, ())
        volume = field.grid.cell_volumes
        return {
            self.SINK: zero.sp(torch.full_like(volume, 2.0)),
            self.SOURCE: zero.add_source(3.0 * volume),
        }


def _balance_equation(
    flow: ShearFlow,
    schemes: FvDiscretization,
    solution: SolverProvider,
    field: CellField,
) -> TurbulenceTransportEquation:
    """``2 k = 3`` with no flux and no diffusion."""
    return TurbulenceTransportEquation(
        EquationName.TURBULENT_KINETIC_ENERGY,
        SolverContext(schemes, solution),
        flow.phi(),
        extrapolated(field, torch.zeros_like(field.data), DK_EFF),
        _Balance(),
        boundary=InletOutletBoundary(flow.phi()),
    )


DIMENSIONS: dict[FieldName, PhlowerDimensionTensor] = {
    K: dimTurbulentKineticEnergy,
    EPSILON: dimTurbulentDissipationRate,
    NU_TILDA: dimViscosity,
}
DISTANCE, RATE = 0.1, 2.0

# Uniform level, dimension and lower-wall condition of each field
# (``None`` keeps zero gradient).
WAVY_FIELDS: dict[
    FieldName,
    tuple[float, PhlowerDimensionTensor, BoundaryCondition | None],
] = {
    K: (1e-2, dimTurbulentKineticEnergy, KqRWallFunctionBC()),
    EPSILON: (1e-2, dimTurbulentDissipationRate, EpsilonWallFunctionBC()),
    OMEGA: (10.0, dimSpecificDissipationRate, OmegaWallFunctionBC()),
    NU_TILDA: (5e-3, dimViscosity, None),
}
RAS_EQUATIONS = [
    pytest.param(config, equation, id=f"{model}-{equation}")
    for model in ("kEpsilon", "realizableKE", "kOmegaSST", "SpalartAllmaras")
    for config in [
        ADAPTER.validate_python({"simulationType": "RAS", "model": model})
    ]
    for equation in closure_of(config).info.terms
]


@pytest.fixture
def wavy_state(
    flow: ShearFlow,
    schemes: FvDiscretization,
    config: TurbulenceConfig,
    dt: float | None,
) -> TurbulenceState:
    """Non-uniform transported fields with wall functions on ``y-``."""
    centers = flow.grid.cell_centers
    shape = 1.0 + 0.3 * torch.sin(2.0 * math.pi * centers[:, 0]) * torch.cos(
        math.pi * centers[:, 1]
    )
    fields = {}
    for name in closure_of(config).info.transported:
        level, dimension, wall = WAVY_FIELDS[name]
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
    @pytest.mark.parametrize("key", ["k", "standard", "realizable", "nuTilda"])
    def test_assembled_terms_are_the_declared_ones(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
        key: str,
    ) -> None:
        sources, name, diffusivity = _sources(flow)[key]
        field = flow.scalar(name, 1.0, DIMENSIONS[name])
        gamma = extrapolated(field, field.data, diffusivity)
        equation = TurbulenceTransportEquation(
            EquationName.TURBULENT_KINETIC_ENERGY,
            SolverContext(schemes, solution),
            flow.phi(),
            gamma,
            sources,
            boundary=InletOutletBoundary(flow.phi()),
        )
        assembled = equation.assemble(field)
        assert set(assembled) == equation.term_names(name)
        assert set(sources.terms(field)) == sources.term_names

    @pytest.mark.parametrize(
        ("floor", "expected"),
        [(0.0, 1.5), (2.0, 2.0)],
        ids=["above-floor", "raised-to-floor"],
    )
    def test_weighted_solve_bounds_the_solution_and_corrects_its_boundary(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
        floor: float,
        expected: float,
    ) -> None:
        field = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
        equation = _balance_equation(flow, schemes, solution, field)
        result = WeightedEquation(equation).solve(
            field, solution, SolvePass(), TimeLevel(), floor=floor
        )
        solved = result.field
        torch.testing.assert_close(
            solved.data, torch.full_like(solved.data, expected)
        )
        assert solved.name == K
        assert result.performance.converged
        assert solved.boundary is not None
        assert solved.boundary.values is not None

    def test_weighted_solve_imposes_the_fixed_cells(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        field = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
        cells = torch.tensor([0, 7])
        values = torch.tensor([7.0, 9.0], dtype=torch.float64)
        equation = _balance_equation(flow, schemes, solution, field)
        solved = (
            WeightedEquation(equation)
            .solve(
                field,
                solution,
                SolvePass(),
                TimeLevel(),
                fixed=(cells, values),
                floor=0.0,
            )
            .field
        )
        expected = torch.full_like(solved.data, 1.5).index_put((cells,), values)
        torch.testing.assert_close(solved.data, expected)

    @pytest.mark.parametrize(("config", "equation"), RAS_EQUATIONS)
    def test_term_weight_sensitivities_of_one_equation_sum_to_zero(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        relaxed_solution: SolverProvider,
        config: TurbulenceConfig,
        equation: EquationName,
        wavy_state: TurbulenceState,
        dt: float | None,
    ) -> None:
        weights = unit_weights(
            equation, closure_of(config).info.terms[equation]
        )
        context = SolverContext(schemes, relaxed_solution, weights)
        out = make_turbulence(config, context).correct(
            flow.velocity(RATE), flow.phi(0.05), wavy_state, time=TimeLevel(dt)
        )
        assert_weights_partition(
            weights, (field.data for field in out.transported.values())
        )
