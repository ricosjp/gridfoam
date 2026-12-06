"""Operator weights and the solve path of ``WeightedEquation``.

A scalar-transport equation with zero diffusivity supplies the terms, so
the time term alone sets the expected diagonal. The steady ``2 T = 3``
stub checks weights, relaxation, fixed cells and the finishing step on a
known answer of 1.5.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import override

import pytest
import torch
from tests.helpers.grids import make_grid

from gridfoam.boundary.conditions.basic import EmptyBC, ZeroGradientBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.equation.context import TimeLevel
from gridfoam.equation.interfaces import IEquation
from gridfoam.equation.scalar import ScalarTransportEquation
from gridfoam.equation.weighted import FixedCells, WeightedEquation
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config.fvschemes import FvSchemesConfig
from gridfoam.meta.config.fvsolution import FvSolutionConfig
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.config.user_defined_eq import (
    ConstantDiffusivity,
    ScalarTransportConfig,
)
from gridfoam.meta.field_names import field_name
from gridfoam.meta.term_names import (
    OperatorWeights,
    TermName,
    UserEquationName,
    ddt_name,
)
from gridfoam.utils.dimensions import dimless

PASSIVE = UserEquationName("passive")
OTHER = UserEquationName("other")
SINK = TermName("sink")
SOURCE = TermName("source")
_STEADY = TimeLevel()


def _equation() -> ScalarTransportEquation:
    config = ScalarTransportConfig.model_validate(
        {
            "name": "passive",
            "field": "T",
            "diffusivity": ConstantDiffusivity(value=0.0),
            "flux": None,
            "source": 0.0,
            "is_transient": True,
        }
    )
    schemes = FvDiscretization(
        FvSchemesConfig.model_validate(
            {
                "ddtSchemes": {"default": "Euler"},
                "laplacianSchemes": {"default": "Gauss linear corrected"},
            }
        )
    )
    return ScalarTransportEquation(schemes, config, None, 0.0)


def _uniform(grid: AxisProjectedGrid, value: float) -> CellField:
    data = torch.full(
        (grid.num_cells,), value, dtype=grid.dtype, device=grid.device
    )
    field = CellField(grid, data, dimless, name=field_name("T"))
    patches: dict[PatchName, ZeroGradientBC | EmptyBC] = {}
    for name, blocks in grid.patches.items():
        if not blocks:
            continue
        if all(block.Sf.abs().sum() == 0 for block in blocks):
            patches[name] = EmptyBC()
        else:
            patches[name] = ZeroGradientBC()
    return correct_boundary(field.with_boundary_conditions(patches))


class _Balance(IEquation):
    """Steady ``2 T = 3`` as an Sp and a source term."""

    @property
    @override
    def name(self) -> UserEquationName:
        return PASSIVE

    @override
    def correct(self, field: CellField) -> CellField:
        return correct_boundary(field)

    @override
    def assemble(
        self, field: CellField, time: TimeLevel = _STEADY
    ) -> Mapping[TermName, FvMatrix]:
        zero = FvMatrix.zeros(field.grid, ())
        volume = field.grid.cell_volumes
        return {
            SINK: zero.sp(torch.full_like(volume, 2.0)),
            SOURCE: zero.add_source(3.0 * volume),
        }


def _provider(relaxation: float | None = None) -> SolverProvider:
    data: dict[str, object] = {
        "solvers": {
            "T": {"solver": "PBiCGStab", "tolerance": 1e-14, "relTol": 0}
        }
    }
    if relaxation is not None:
        data["relaxationFactors"] = {"equations": {"T": relaxation}}
    return SolverProvider(FvSolutionConfig.model_validate(data))


def _solve(
    weights: OperatorWeights | None = None,
    *,
    relaxation: float | None = None,
    fixed: FixedCells | None = None,
) -> CellField:
    """Solve ``2 T = 3`` from a uniform ``T = 1``."""
    field = _uniform(make_grid(), 1.0)
    equation = WeightedEquation(_Balance(), weights, fixed=fixed)
    return equation.solve(field, _provider(relaxation)).field


class TestNumerics:
    def test_operator_weight_keyed_by_equation_scales_term(self) -> None:
        grid = make_grid()
        field = _uniform(grid, 2.0).store_old_time(0.1)
        label = field_name("T")
        weight = torch.tensor(2.0, dtype=grid.dtype, device=grid.device)
        operators: OperatorWeights = {
            (UserEquationName("passive"), ddt_name(label)): weight
        }
        equation = _equation()
        matrix = WeightedEquation(equation, operators).matrix(
            field, TimeLevel(0.1)
        )
        torch.testing.assert_close(matrix.diag, 2.0 * grid.cell_volumes / 0.1)

    def test_solve_with_only_time_term_restores_old_field(self) -> None:
        grid = make_grid()
        field = _uniform(grid, 1.5).store_old_time(0.1)
        unknown = field.with_data(torch.zeros_like(field.data))
        solution = FvSolutionConfig.model_validate(
            {
                "solvers": {
                    "T": {
                        "solver": "PCG",
                        "preconditioner": "none",
                        "tolerance": 1e-14,
                        "relTol": 0.0,
                    }
                }
            }
        )
        equation = _equation()
        result = WeightedEquation(equation).solve(
            unknown, SolverProvider(solution), time=TimeLevel(0.1)
        )
        torch.testing.assert_close(
            result.field.data, torch.full_like(field.data, 1.5)
        )

    def test_unweighted_steady_balance_is_solved(self) -> None:
        solved = _solve()
        torch.testing.assert_close(
            solved.data, torch.full_like(solved.data, 1.5)
        )

    @pytest.mark.parametrize(
        ("key", "expected"),
        [((PASSIVE, SOURCE), 3.0), ((OTHER, SINK), 1.5)],
        ids=["own-equation", "other-equation-ignored"],
    )
    def test_weight_applies_only_to_its_own_equation(
        self, key: tuple[UserEquationName, TermName], expected: float
    ) -> None:
        # Doubling the own source gives 2 T = 6; another equation's key
        # is ignored.
        solved = _solve({key: torch.tensor(2.0, dtype=torch.float64)})
        torch.testing.assert_close(
            solved.data, torch.full_like(solved.data, expected)
        )

    def test_relaxation_blends_with_the_previous_field(self) -> None:
        # alpha = 0.5: T = alpha * 1.5 + (1 - alpha) * T_old.
        solved = _solve(relaxation=0.5)
        torch.testing.assert_close(
            solved.data, torch.full_like(solved.data, 0.5 * 1.5 + 0.5 * 1.0)
        )

    def test_fixed_cells_keep_their_values(self) -> None:
        cells = torch.tensor([0, 7], dtype=torch.long)
        values = torch.tensor([7.0, 9.0], dtype=torch.float64)
        solved = _solve(fixed=(cells, values))
        torch.testing.assert_close(solved.data[cells], values)
        others = torch.ones(solved.data.shape[0], dtype=torch.bool)
        others[cells] = False
        torch.testing.assert_close(
            solved.data[others],
            torch.full((int(others.sum()),), 1.5, dtype=torch.float64),
        )

    def test_finish_replaces_the_equation_correction(self) -> None:
        field = _uniform(make_grid(), 1.0)
        equation = WeightedEquation(
            _Balance(), finish=lambda solved: solved.with_data(solved.data + 1)
        )
        solved = equation.solve(field, _provider()).field
        torch.testing.assert_close(
            solved.data, torch.full_like(solved.data, 2.5)
        )
