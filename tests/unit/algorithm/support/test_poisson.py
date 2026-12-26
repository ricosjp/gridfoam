"""Non-orthogonal Poisson solve with flux correction."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from unittest.mock import patch

import pytest
import pyvista as pv
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import immersed_plane_grid, make_grid
from torch import Tensor

from gridfoam.algorithm.support import poisson
from gridfoam.algorithm.support.poisson import (
    PoissonConstraints,
    balance_fixed_flux,
    solve_poisson,
)
from gridfoam.algorithm.support.regions import PressureRegions
from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.correct import (
    correct_boundary,
    evaluate_local_boundaries,
)
from gridfoam.core.fields.boundary import require_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.div import gauss_div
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
    @pytest.mark.parametrize("n", [1, 4])
    def test_singleton_flux_reduction_is_scoped_to_one_solve(
        self, n: int
    ) -> None:
        grid = make_grid((n, 1, 1))
        field = _unknown(grid)
        reference = PressureRegions.from_field(field).reference(0, 0.0, "p")
        flux = FaceField.zeros(grid, dimLength)
        with patch.object(
            poisson,
            "_isolated_source_tolerance",
            wraps=poisson._isolated_source_tolerance,
        ) as reduction:
            for count in (1, 2):
                solve_poisson(
                    field,
                    _scheme(),
                    _solver(),
                    n_non_orthogonal=2,
                    reference=reference,
                    source_flux=flux,
                )
                assert reduction.call_count == (count if n == 1 else 0)

    @pytest.mark.parametrize("theta", [0.03, -0.03])
    def test_snapped_flux_preserves_source_and_gradient(
        self, tmp_path: Path, theta: float
    ) -> None:
        """A cut near either side transfers the prescribed value to the flux."""
        grid = immersed_plane_grid(tmp_path, 8, theta)
        level = torch.tensor(0.7, dtype=grid.dtype, requires_grad=True)
        zero = DirichletBC(torch.tensor(0.0))
        field = _unknown(
            grid,
            {_P.X_MINUS: zero, _P.X_PLUS: zero, "_default": DirichletBC(level)},
        )
        rhs = torch.full_like(grid.cell_volumes, 2.0)
        phi = FaceField.zeros(grid, dimLength).store_old_time(0.1)
        solved = solve_poisson(
            field, _scheme(), _solver(), n_non_orthogonal=1, rhs=rhs, phi=phi
        )
        assert all(record.converged for record in solved.performances)
        torch.testing.assert_close(solved.field.data[3], level)
        assert solved.phi is not None
        assert solved.phi.old_time is phi.old_time
        assert solved.phi.delta_t0 == phi.delta_t0
        torch.testing.assert_close(
            gauss_div(grid, solved.phi), -rhs, atol=1e-10, rtol=0
        )
        # The derivative solves a homogeneous equation from the end of
        # the channel to the fixed cell, with unit value at its centre.
        if theta > 0:
            outflow = solved.phi.immersed_owner
            length = 0.4375
        else:
            outflow = solved.phi.immersed_neighbour
            length = 1.0 - 0.4375
        (gradient,) = torch.autograd.grad(outflow.sum(), level)
        assert float(gradient) == pytest.approx(-0.01 / length, abs=1e-10)

    @pytest.mark.parametrize("fraction", [1.0, 0.5, 0.0])
    def test_snapped_faces_share_imbalance_by_area(
        self, tmp_path: Path, fraction: float
    ) -> None:
        """Two cuts of cell 11 have areas in ratio 2:1 on opposite sides."""
        path = tmp_path / "inclined.stl"
        pv.Plane(
            center=(0.44, 0.375, 0.05),
            direction=(1, -0.5, 0),
            i_size=3.0,
            j_size=3.0,
        ).triangulate().save(path)
        grid = make_grid(resolution=(8, 4, 1), mesh_path=path)
        field = _unknown(grid, {"_default": DirichletBC(torch.tensor(0.0))})
        evaluations = evaluate_local_boundaries(field)
        kind = BoundaryKind.IMMERSED
        key = ("_default", kind, FaceSide.NEIGHBOUR)
        weight, value, gradient = evaluations[key]
        evaluations[key] = (fraction * weight, value, gradient)
        boundary = require_boundary(correct_boundary(field, evaluations))

        owner = (grid.boundary_cells(kind, FaceSide.OWNER) == 11).to(grid.dtype)
        neighbour = (grid.boundary_cells(kind, FaceSide.NEIGHBOUR) == 11).to(
            grid.dtype
        )
        assert owner.sum() == neighbour.sum() == 1
        phi = FaceField.from_faces(
            grid,
            dimLength,
            immersed_owner=4 * owner,
            immersed_neighbour=-neighbour,
        )
        balanced = balance_fixed_flux(phi, boundary)
        # Split the excess 3 into 2 and 1 only for two Dirichlet faces.
        # A mixed or Neumann face keeps its original flux of -1.
        remaining = 2.0 if fraction == 1.0 else 1.0
        expected = FaceField.from_faces(
            grid,
            dimLength,
            immersed_owner=remaining * owner,
            immersed_neighbour=-remaining * neighbour,
        )
        torch.testing.assert_close(balanced.pack(), expected.pack())

    @pytest.mark.parametrize(
        ("solver", "preconditioner"),
        [("PCG", "DIC"), ("PBiCGStab", "DILU"), ("GAMG", "none")],
    )
    def test_linear_channel_recovers_p_equals_x(
        self, solver: str, preconditioner: str
    ) -> None:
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

    def test_returned_field_has_corrected_boundary_values(self) -> None:
        grid = make_grid()
        result = solve_poisson(
            _channel(grid), _scheme(), _solver(), n_non_orthogonal=0
        )
        patch = grid.patches[_P.X_PLUS][0]
        psi = require_boundary(result.field).psi
        side = psi.boundary_side(BoundaryKind.DOMAIN, FaceSide.OWNER)
        assert side[patch.idx].tolist() == [1.0] * 4

    @pytest.mark.parametrize("gamma", [1.0, 0.5, 2.0])
    def test_flux_is_reduced_by_gamma_times_diffusive_flux(
        self, gamma: float
    ) -> None:
        """``grad p = e_x``, so ``phi -= gamma |Sf| snGrad p = -gamma Sf_x``."""
        grid = make_grid()
        result = solve_poisson(
            _channel(grid),
            _scheme(),
            _solver(),
            n_non_orthogonal=0,
            phi=FaceField.zeros(grid, dimLength),
            gamma=gamma,
        )
        assert result.phi is not None
        torch.testing.assert_close(
            result.phi.single,
            -gamma * grid.internal.Sf_s[:, 0],
            atol=1e-10,
            rtol=0,
        )
        domain_sf = grid.boundary_Sf(BoundaryKind.DOMAIN, FaceSide.OWNER)
        torch.testing.assert_close(
            result.phi.domain, -gamma * domain_sf[:, 0], atol=1e-10, rtol=0
        )

    def test_uniform_source_matches_dense_1d_solve(self) -> None:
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
    def test_reference_cell_fixes_level_of_all_neumann_problem(
        self, value: float
    ) -> None:
        grid = make_grid()
        field = _unknown(grid)
        reference = PressureRegions.from_field(field).reference(5, value, "p")
        assert reference is not None
        assert reference.cells.tolist() == [5]
        assert reference.values.tolist() == [value]
        result = solve_poisson(
            field,
            _scheme(),
            _solver(),
            n_non_orthogonal=0,
            reference=reference,
        )
        torch.testing.assert_close(
            result.field.data,
            torch.full((grid.num_cells,), value, dtype=grid.dtype),
            atol=1e-10,
            rtol=0.0,
        )

    @pytest.mark.parametrize("n_non_orthogonal", [0, 1, 3])
    def test_one_record_per_non_orthogonal_pass(
        self, n_non_orthogonal: int
    ) -> None:
        grid = make_grid()
        result = solve_poisson(
            _channel(grid),
            _scheme(),
            _solver(),
            n_non_orthogonal=n_non_orthogonal,
        )
        solvers = [record.solver for record in result.performances]
        assert solvers == ["PCG"] * (n_non_orthogonal + 1)

    def test_gradient_wrt_dirichlet_value_matches_linear_solution(
        self,
    ) -> None:
        """``p = level * x`` exactly, so ``d sum(p) / d level = sum(x)``."""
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
    @pytest.mark.parametrize("invalid", ["grid", "scalar"])
    def test_reject_invalid_source_flux_even_without_a_reference(
        self, invalid: str
    ) -> None:
        grid = make_grid()
        field = correct_boundary(_channel(grid))
        other = make_grid() if invalid == "grid" else grid
        flux = FaceField.zeros(
            other, dimLength, () if invalid == "grid" else (3,)
        )
        with pytest.raises(ValueError, match=invalid):
            PoissonConstraints(None, flux).apply(
                FvMatrix.zeros(grid, ()), require_boundary(field)
            )

    def test_negative_non_orthogonal_correctors_are_rejected(self) -> None:
        grid = make_grid()
        with pytest.raises(ValueError, match="nNonOrthogonalCorrectors"):
            solve_poisson(
                _channel(grid), _scheme(), _solver(), n_non_orthogonal=-1
            )

    def test_vector_flux_is_rejected(self) -> None:
        grid = make_grid()
        with pytest.raises(ValueError, match="scalar"):
            solve_poisson(
                _channel(grid),
                _scheme(),
                _solver(),
                n_non_orthogonal=0,
                phi=FaceField.zeros(grid, dimLength, (3,)),
            )

    def test_flux_with_wrong_dimension_is_rejected(self) -> None:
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
