"""Turbulence field helpers: scalar checks, extrapolation and bounding.

The bounded-solve test drives ``WeightedEquation`` with
``clamp_and_correct`` as its finishing step, the way every turbulence
field is solved. Weights, relaxation and fixed cells are rules of
``WeightedEquation`` and are tested in ``tests/unit/equation``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.equation.context import TimeLevel
from gridfoam.equation.interfaces import IEquation
from gridfoam.equation.weighted import WeightedEquation
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.performance import SolverPerformance
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import FvSolutionConfig
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import FieldName
from gridfoam.meta.term_names import (
    TermName,
)
from gridfoam.physics.turbulence._fields import (
    clamp_and_correct,
    extrapolated,
    require_scalar,
)
from gridfoam.utils.dimensions import (
    dimless,
    dimTurbulentKineticEnergy,
    dimViscosity,
)

if TYPE_CHECKING:
    from tests.unit.physics.turbulence.conftest import ShearFlow

DTYPE = torch.float64
SOURCE = TermName("source")
SINK = TermName("sink")

_STEADY = TimeLevel()


def _decay_terms(
    flow: ShearFlow, coefficient: float, source: float
) -> dict[TermName, FvMatrix]:
    """``coefficient * phi = source`` as an Sp and a source matrix."""
    zero = FvMatrix.zeros(flow.grid, ())
    volume = flow.grid.cell_volumes
    return {
        SINK: zero.sp(torch.full_like(volume, coefficient)),
        SOURCE: zero.add_source(volume * source),
    }


class _Terms(IEquation):
    """Fixed term matrices of the k equation."""

    def __init__(self, terms: dict[TermName, FvMatrix]) -> None:
        self.terms = terms

    @property
    @override
    def name(self) -> EquationName:
        return EquationName.TURBULENT_KINETIC_ENERGY

    @override
    def correct(self, field: CellField) -> CellField:
        return field

    @override
    def assemble(
        self, field: CellField, time: TimeLevel = _STEADY
    ) -> dict[TermName, FvMatrix]:
        return self.terms


def _solve_bounded(
    flow: ShearFlow, field: CellField, *, floor: float
) -> tuple[CellField, SolverPerformance]:
    """Solve ``2 k = 3`` the way a turbulence field is solved."""
    phi = flow.phi()

    def bound(solved: CellField) -> CellField:
        return clamp_and_correct(solved, floor, phi)

    equation = WeightedEquation(
        _Terms(_decay_terms(flow, 2.0, 3.0)), finish=bound
    )
    provider = SolverProvider(
        FvSolutionConfig.model_validate(
            {
                "solvers": {
                    "k": {
                        "solver": "PBiCGStab",
                        "tolerance": 1e-14,
                        "relTol": 0,
                    }
                }
            }
        )
    )
    result = equation.solve(field, provider)
    return result.field, result.performance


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

    def test_clamp_replaces_a_nonpositive_cell_by_its_face_average(
        self, flow: ShearFlow
    ) -> None:
        # Cell 5 is interior with four neighbours of value 2, so its
        # face values are 1 and the average is 1.
        data = torch.full((flow.grid.num_cells,), 2.0, dtype=DTYPE)
        data[5] = -1.0
        field = flow.scalar("k", 2.0, dimTurbulentKineticEnergy).with_data(data)
        bounded = clamp_and_correct(field, 0.0, flow.phi())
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
        bounded = clamp_and_correct(field, 0.5, flow.phi())
        assert bounded.data[5] == pytest.approx(0.5)
        assert torch.all(bounded.data >= 0.5)

    def test_clamp_leaves_a_valid_field_untouched(
        self, flow: ShearFlow
    ) -> None:
        data = torch.linspace(0.5, 3.0, flow.grid.num_cells, dtype=DTYPE)
        field = flow.scalar("k", 1.0, dimTurbulentKineticEnergy).with_data(data)
        torch.testing.assert_close(
            clamp_and_correct(field, 0.1, flow.phi()).data, data
        )

    def test_clamp_corrects_the_boundary_once_with_the_supplied_function(
        self, flow: ShearFlow
    ) -> None:
        seen: list[CellField] = []

        def record(field: CellField) -> CellField:
            seen.append(field)
            return field

        field = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
        clamp_and_correct(field, 0.1, flow.phi(), record)
        assert len(seen) == 1

    @pytest.mark.gpu
    def test_clamp_matches_cuda(self) -> None:
        def run(grid: IGrid) -> Tensor:
            data = torch.linspace(
                -1.0, 2.0, grid.num_cells, dtype=DTYPE, device=grid.device
            )
            field = CellField(
                grid, data, dimTurbulentKineticEnergy, name=FieldName("k")
            )
            return clamp_and_correct(
                field,
                0.1,
                FaceField.filled(grid, dimless, 0.0),
                lambda bounded: bounded,
            ).data

        assert_matches_cuda(run, make_grid())

    @pytest.mark.parametrize(
        ("floor", "expected"),
        [(0.0, 1.5), (2.0, 2.0)],
        ids=["above-floor", "raised-to-floor"],
    )
    def test_bounded_solve_clamps_the_solution_in_its_finish_step(
        self, flow: ShearFlow, floor: float, expected: float
    ) -> None:
        # 2 k = 3 gives 1.5 in every cell; a floor of 2 raises it.
        field = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
        solved, performance = _solve_bounded(flow, field, floor=floor)
        torch.testing.assert_close(
            solved.data,
            torch.full((flow.grid.num_cells,), expected, dtype=DTYPE),
        )
        assert performance.converged
        assert solved.boundary is not None
        assert solved.boundary.values is not None
