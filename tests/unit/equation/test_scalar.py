"""Scalar-transport assembly: time, diffusion and source."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import EmptyBC, ZeroGradientBC
from gridfoam.boundary.conditions.flow import InletOutletBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.equation.context import TimeLevel
from gridfoam.equation.scalar import ScalarTransportEquation
from gridfoam.equation.weighted import WeightedEquation
from gridfoam.fv.discretization import FvDiscretization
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
    UserEquationName,
    ddt_name,
    laplacian_name,
    source_name,
)
from gridfoam.utils.dimensions import dimless, dimVelocity


def _config(**overrides: object) -> ScalarTransportConfig:
    data: dict[str, object] = {
        "name": "passive",
        "field": "T",
        "diffusivity": ConstantDiffusivity(value=0.0),
        "flux": None,
        "source": 1.5,
        "is_transient": True,
    }
    data.update(overrides)
    return ScalarTransportConfig.model_validate(data)


def _scheme() -> FvDiscretization:
    return FvDiscretization(
        FvSchemesConfig.model_validate(
            {
                "ddtSchemes": {"default": "Euler"},
                "laplacianSchemes": {"default": "Gauss linear corrected"},
            }
        )
    )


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


def _source(grid: AxisProjectedGrid) -> Tensor:
    field = _uniform(grid, 1.0).store_old_time(0.1)
    equation = ScalarTransportEquation(_scheme(), _config(), None, 0.0)
    terms = equation.assemble(field, TimeLevel(0.1))
    return terms[source_name(field_name("T"))].source


class TestErrorHandling:
    """Flux, name and rank checks made before assembly."""

    def test_unexpected_flux_is_rejected(self) -> None:
        grid = make_grid()
        flux = FaceField.zeros(grid, dimless, name=field_name("phi"))
        with pytest.raises(ValueError, match="flux was not configured"):
            ScalarTransportEquation(_scheme(), _config(), flux, 0.0)

    def test_missing_flux_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="missing flux"):
            ScalarTransportEquation(_scheme(), _config(flux="phi"), None, 0.0)

    def test_field_name_must_match_the_configuration(self) -> None:
        grid = make_grid()
        equation = ScalarTransportEquation(_scheme(), _config(), None, 0.0)
        field = CellField.zeros(grid, dimless, name=field_name("U"))
        with pytest.raises(ValueError, match="solves"):
            equation.assemble(field)

    def test_vector_unknown_is_rejected(self) -> None:
        grid = make_grid()
        equation = ScalarTransportEquation(_scheme(), _config(), None, 0.0)
        data = torch.zeros(grid.num_cells, 3, dtype=grid.dtype)
        field = CellField(grid, data, dimVelocity, name=field_name("T"))
        with pytest.raises(ValueError, match="scalar"):
            equation.assemble(field)

    def test_inlet_outlet_requires_a_flux(self) -> None:
        grid = make_grid()
        equation = ScalarTransportEquation(_scheme(), _config(), None, 0.0)
        field = _uniform(grid, 1.0)
        assert field.boundary is not None
        patches = dict(field.boundary.patches)
        inlet = next(iter(patches))
        patches[inlet] = InletOutletBC(torch.zeros((), dtype=grid.dtype))
        field = field.with_boundary_conditions(patches)
        with pytest.raises(ValueError, match="inletOutlet"):
            equation.correct(field)


class TestNumerics:
    """Euler diagonal, zero diffusion and a uniform source."""

    def test_assembly_matches_the_cell_volumes(self) -> None:
        grid = make_grid()
        field = _uniform(grid, 2.0).store_old_time(0.1)
        equation = ScalarTransportEquation(_scheme(), _config(), None, 0.0)
        terms = equation.assemble(field, TimeLevel(0.1))
        label = field_name("T")
        volume = grid.cell_volumes
        torch.testing.assert_close(
            terms[source_name(label)].source, 1.5 * volume
        )
        torch.testing.assert_close(terms[ddt_name(label)].diag, volume / 0.1)
        torch.testing.assert_close(
            terms[laplacian_name(label)].diag, torch.zeros_like(volume)
        )

    def test_operator_weight_scales_the_time_term(self) -> None:
        grid = make_grid()
        field = _uniform(grid, 2.0).store_old_time(0.1)
        label = field_name("T")
        weight = torch.tensor(2.0, dtype=grid.dtype, device=grid.device)
        operators: OperatorWeights = {
            (UserEquationName("passive"), ddt_name(label)): weight
        }
        equation = ScalarTransportEquation(
            _scheme(), _config(source=0.0), None, 0.0
        )
        matrix = WeightedEquation(equation, operators).matrix(
            field, TimeLevel(0.1)
        )
        torch.testing.assert_close(matrix.diag, 2.0 * grid.cell_volumes / 0.1)

    def test_zero_diffusion_solve_restores_the_old_field(self) -> None:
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
        equation = ScalarTransportEquation(
            _scheme(), _config(source=0.0), None, 0.0
        )
        result = WeightedEquation(equation).solve(
            unknown, SolverProvider(solution), time=TimeLevel(0.1)
        )
        torch.testing.assert_close(
            result.field.data, torch.full_like(field.data, 1.5)
        )

    @pytest.mark.gpu
    def test_source_matches_cuda(self) -> None:
        assert_matches_cuda(_source, make_grid())
