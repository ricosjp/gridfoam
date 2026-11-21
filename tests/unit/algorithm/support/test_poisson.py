"""Non-orthogonal Poisson solve with flux correction."""

from __future__ import annotations

from collections.abc import Mapping

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.algorithm.support.poisson import solve_poisson
from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.core.fields.boundary import require_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.meta.config import FvSchemesConfig
from gridfoam.meta.config.fvsolution import SolverConfig, parse_solver_config
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import BoundaryKind, DomainBoundaryPatch, FaceSide
from gridfoam.meta.field_names import PRESSURE
from gridfoam.utils.dimensions import (
    DimensionMismatchError,
    dimLength,
    dimless,
)

_P = DomainBoundaryPatch
_EMPTY = (_P.Z_MINUS, _P.Z_PLUS)


def _scheme() -> FvDiscretization:
    return FvDiscretization(
        FvSchemesConfig.model_validate(
            {
                "laplacianSchemes": {"default": "Gauss linear corrected"},
                "snGradSchemes": {"default": "corrected"},
                "interpolationSchemes": {"default": "linear"},
                "gradSchemes": {"default": "Gauss linear"},
                "divSchemes": {"default": "none"},
                "ddtSchemes": {"default": "steadyState"},
            }
        )
    )


def _solver(name: str = "PCG", preconditioner: str = "DIC") -> SolverConfig:
    return parse_solver_config(
        {
            "solver": name,
            "preconditioner": preconditioner,
            "tolerance": 1e-12,
            "relTol": 0.0,
            "maxIter": 500,
        }
    )


def _unknown(
    grid: AxisProjectedGrid,
    overrides: Mapping[PatchName, BoundaryCondition] | None = None,
) -> CellField:
    conditions: dict[PatchName, BoundaryCondition] = {
        name: EmptyBC() if name in _EMPTY else ZeroGradientBC()
        for name in grid.patches
    }
    conditions.update(overrides or {})
    return CellField.zeros(
        grid, dimless, boundary_conditions=conditions, name=PRESSURE
    )


def _channel(grid: AxisProjectedGrid) -> CellField:
    """``p = 0`` at x-, ``p = 1`` at x+: the solution is ``p = x``."""
    return _unknown(
        grid,
        {
            _P.X_MINUS: DirichletBC(torch.tensor(0.0)),
            _P.X_PLUS: DirichletBC(torch.tensor(1.0)),
        },
    )


class TestNumerics:
    @pytest.mark.parametrize(
        ("solver", "preconditioner"),
        [("PCG", "DIC"), ("PBiCGStab", "DILU"), ("GAMG", "none")],
    )
    def test_linear_channel(self, solver: str, preconditioner: str) -> None:
        grid = make_grid()
        result = solve_poisson(
            _channel(grid),
            _scheme(),
            _solver(solver, preconditioner),
            n_non_orthogonal=0,
        )
        torch.testing.assert_close(
            result.field.data, grid.cell_centers[:, 0], atol=1e-10, rtol=0.0
        )
        assert result.phi is None
        assert len(result.performances) == 1

    def test_boundary_is_corrected(self) -> None:
        grid = make_grid()
        result = solve_poisson(
            _channel(grid), _scheme(), _solver(), n_non_orthogonal=0
        )
        patch = grid.patches[_P.X_PLUS][0]
        psi = require_boundary(result.field).psi
        side = psi.boundary_side(BoundaryKind.DOMAIN, FaceSide.OWNER)
        assert side[patch.idx].tolist() == [1.0] * 4

    def test_flux_is_reduced_by_diffusive_flux(self) -> None:
        grid = make_grid()
        phi = FaceField.zeros(grid, dimLength)
        result = solve_poisson(
            _channel(grid),
            _scheme(),
            _solver(),
            n_non_orthogonal=0,
            phi=phi,
        )
        assert result.phi is not None
        # grad p = e_x, so phi -= |Sf| snGrad p is -Sf_x on every face.
        torch.testing.assert_close(
            result.phi.single, -grid.internal.Sf_s[:, 0], atol=1e-10, rtol=0
        )
        domain_sf = grid.boundary_Sf(BoundaryKind.DOMAIN, FaceSide.OWNER)
        torch.testing.assert_close(
            result.phi.domain, -domain_sf[:, 0], atol=1e-10, rtol=0
        )

    @pytest.mark.parametrize("gamma", [0.5, 2.0])
    def test_flux_scales_with_gamma(self, gamma: float) -> None:
        grid = make_grid()
        result = solve_poisson(
            _channel(grid),
            _scheme(),
            _solver(),
            n_non_orthogonal=0,
            gamma=gamma,
            phi=FaceField.zeros(grid, dimLength),
        )
        assert result.phi is not None
        torch.testing.assert_close(
            result.phi.single,
            -gamma * grid.internal.Sf_s[:, 0],
            atol=1e-10,
            rtol=0,
        )

    def test_source_term(self) -> None:
        grid = make_grid()
        rhs = torch.full((grid.num_cells,), 2.0, dtype=grid.dtype)
        zero_ends = _unknown(
            grid,
            {
                _P.X_MINUS: DirichletBC(torch.tensor(0.0)),
                _P.X_PLUS: DirichletBC(torch.tensor(0.0)),
            },
        )
        result = solve_poisson(
            zero_ends, _scheme(), _solver(), n_non_orthogonal=0, rhs=rhs
        )
        # Every row is the 1D problem: unit couplings between cells and a
        # half-spacing Dirichlet face (coefficient 2) at each end.
        h = 0.25
        dense = (
            torch.diag(torch.full((4,), -2.0, dtype=grid.dtype))
            + torch.diag(torch.ones(3, dtype=grid.dtype), 1)
            + torch.diag(torch.ones(3, dtype=grid.dtype), -1)
        )
        dense[0, 0] = dense[3, 3] = -3.0
        line = torch.linalg.solve(
            dense, torch.full((4,), 2.0 * h * h, dtype=grid.dtype)
        )
        column = torch.round(grid.cell_centers[:, 0] / h - 0.5).long()
        torch.testing.assert_close(
            result.field.data, line[column], atol=1e-10, rtol=0.0
        )
        x = grid.cell_centers[:, 0]
        assert bool((result.field.data < 0).all())
        assert float((result.field.data - x * (x - 1.0)).abs().max()) < 0.02

    @pytest.mark.parametrize("value", [0.0, 3.0])
    def test_reference_sets_level(self, value: float) -> None:
        grid = make_grid()
        result = solve_poisson(
            _unknown(grid),
            _scheme(),
            _solver(),
            n_non_orthogonal=0,
            reference=(5, value),
        )
        torch.testing.assert_close(
            result.field.data,
            torch.full((grid.num_cells,), value, dtype=grid.dtype),
            atol=1e-10,
            rtol=0.0,
        )

    @pytest.mark.parametrize("n_non_orthogonal", [0, 1, 3])
    def test_one_record_per_iteration(self, n_non_orthogonal: int) -> None:
        grid = make_grid()
        result = solve_poisson(
            _channel(grid),
            _scheme(),
            _solver(),
            _solver("PBiCGStab", "DILU"),
            n_non_orthogonal=n_non_orthogonal,
        )
        solvers = [record.solver for record in result.performances]
        assert len(solvers) == n_non_orthogonal + 1
        assert solvers[-1] == "PBiCGStab"
        assert set(solvers[:-1]) <= {"PCG"}

    def test_boundary_value_gradient(self) -> None:
        grid = make_grid()
        level = torch.tensor(1.0, dtype=grid.dtype, requires_grad=True)
        unknown = _unknown(
            grid,
            {
                _P.X_MINUS: DirichletBC(torch.tensor(0.0)),
                _P.X_PLUS: DirichletBC(level),
            },
        )
        result = solve_poisson(
            unknown, _scheme(), _solver(), n_non_orthogonal=0
        )
        (gradient,) = torch.autograd.grad(result.field.data.sum(), level)
        expected = float(grid.cell_centers[:, 0].sum())
        assert float(gradient) == pytest.approx(expected, rel=1e-8)


class TestErrorHandling:
    def test_negative_correctors(self) -> None:
        grid = make_grid()
        with pytest.raises(ValueError, match="nNonOrthogonalCorrectors"):
            solve_poisson(
                _channel(grid), _scheme(), _solver(), n_non_orthogonal=-1
            )

    def test_vector_flux(self) -> None:
        grid = make_grid()
        with pytest.raises(ValueError, match="scalar"):
            solve_poisson(
                _channel(grid),
                _scheme(),
                _solver(),
                n_non_orthogonal=0,
                phi=FaceField.zeros(grid, dimLength, (3,)),
            )

    def test_flux_dimension_mismatch(self) -> None:
        grid = make_grid()
        with pytest.raises(DimensionMismatchError):
            solve_poisson(
                _channel(grid),
                _scheme(),
                _solver(),
                n_non_orthogonal=0,
                phi=FaceField.zeros(grid, dimless),
            )


def _solved(grid: AxisProjectedGrid) -> Tensor:
    result = solve_poisson(
        _channel(grid), _scheme(), _solver(), n_non_orthogonal=1
    )
    return result.field.data


@pytest.mark.gpu
def test_solve_poisson_matches_cuda() -> None:
    assert_matches_cuda(_solved, make_grid())
