"""Laplacian of a linear field, of a quadratic profile, and its order.

The order tests solve the manufactured 2-D problem
``-laplacian(psi) = 2 pi^2 sin(pi x) sin(pi y)``, ``psi = 0`` on the
walls, on 16 and 32 cells per side.  The refined meshes split the
square ``[0.25, 0.75]^2`` once, so 2:1 faces sit on a fixed curve.
``verifications/order/spatial_order`` runs the full study.
"""

from __future__ import annotations

import math

import pytest
import torch
from tests.helpers.convergence import assert_refinement
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.fields import (
    interior_mask,
    is_empty_patch,
    linear_scalar_field,
)
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.operators.laplacian import fvc_laplacian, laplacian
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import KrylovSolverConfig
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import (
    DomainBoundaryPatch,
    LaplacianScheme,
    PreconditionerType,
    SolverType,
)
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless

_LINEAR = tuple(
    scheme for scheme in LaplacianScheme if not scheme.is_harmonic()
)


def _interior_laplacian(
    grid: AxisProjectedGrid, scheme: LaplacianScheme
) -> Tensor:
    return fvc_laplacian(linear_scalar_field(grid), scheme)[interior_mask(grid)]


def _quadratic_field(grid: AxisProjectedGrid) -> CellField:
    """``x^2`` with the boundary-point value on each domain patch."""
    data = grid.cell_centers[:, 0] ** 2
    field = CellField(grid, data, dimless, name=field_name("T"))
    patches: dict[PatchName, DirichletBC | EmptyBC] = {}
    for name, blocks in grid.patches.items():
        if is_empty_patch(grid, name):
            patches[name] = EmptyBC()
            continue
        block = blocks[0]
        point = block.face_centers(grid.cell_centers)
        patches[name] = DirichletBC(point[:, 0] ** 2)
    return correct_boundary(field.with_boundary_conditions(patches))


def _quadratic_laplacian(
    grid: AxisProjectedGrid, scheme: LaplacianScheme
) -> Tensor:
    return fvc_laplacian(_quadratic_field(grid), scheme)[interior_mask(grid)]


_CENTER = [((0.25, 0.25, 0.0), (0.75, 0.75, 0.1), 1)]
_SPANWISE = (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS)
_TIGHT = KrylovSolverConfig(
    solver=SolverType.PCG,
    preconditioner=PreconditionerType.DIAGONAL,
    tolerance=1e-12,
    relTol=0.0,
    maxIter=5000,
)


def _manufactured_error(
    cells: int, scheme: LaplacianScheme, *, refined: bool
) -> float:
    """Volume-weighted L2 error of the converged manufactured solution.

    ``corrected`` repeats the solve with the explicit hanging-face
    correction re-evaluated until it settles, as
    ``nNonOrthogonalCorrectors`` would.
    """
    grid = make_grid(
        (cells, cells, 1),
        target_level=1 if refined else 0,
        refinement_regions=_CENTER if refined else None,
    )
    zero = torch.zeros((), dtype=grid.dtype)
    patches: dict[PatchName, DirichletBC | EmptyBC] = {
        patch: EmptyBC() if patch in _SPANWISE else DirichletBC(zero)
        for patch in grid.patches
    }
    field = correct_boundary(
        CellField.zeros(
            grid, dimless, name=field_name("psi")
        ).with_boundary_conditions(patches)
    )
    exact = torch.sin(math.pi * grid.cell_centers[:, :2]).prod(dim=1)
    source = -2.0 * math.pi**2 * exact * grid.cell_volumes
    for _ in range(30):
        matrix = laplacian(1.0, field, scheme).add_source(source)
        values, performance = solve(matrix, _TIGHT)
        assert performance.converged
        change = float((values - field.data).abs().max())
        field = correct_boundary(field.with_data(values))
        if not scheme.sn_grad.is_corrected() or change < 1e-10:
            break
    else:
        pytest.fail("hanging-face correction did not settle")
    volume = grid.cell_volumes
    error = field.data - exact
    return float(torch.sqrt((error**2 * volume).sum() / volume.sum()))


class TestErrorHandling:
    """Diffusivity rank and finiteness."""

    @pytest.mark.parametrize("gamma", [math.nan, math.inf, -math.inf])
    def test_nonfinite_scalar_diffusivity_raises(self, gamma: float) -> None:
        grid = make_grid()
        with pytest.raises(ValueError, match="finite"):
            laplacian(gamma, linear_scalar_field(grid))

    def test_vector_diffusivity_raises(self) -> None:
        grid = make_grid()
        gamma = linear_scalar_field(grid).with_data(
            torch.zeros(grid.num_cells, 3, dtype=grid.dtype, device=grid.device)
        )
        with pytest.raises(ValueError, match="scalar"):
            laplacian(gamma, linear_scalar_field(grid))

    def test_nonfinite_field_diffusivity_raises(self) -> None:
        grid = make_grid()
        gamma = linear_scalar_field(grid)
        data = torch.ones(grid.num_cells, dtype=grid.dtype, device=grid.device)
        data[0] = math.nan
        gamma = correct_boundary(gamma.with_data(data))
        with pytest.raises(ValueError, match="finite"):
            laplacian(gamma, linear_scalar_field(grid))


class TestNumerics:
    """A linear field is harmonic; ``x^2`` has Laplacian ``2``."""

    @pytest.mark.parametrize("scheme", _LINEAR)
    def test_linear_field_is_harmonic(self, scheme: LaplacianScheme) -> None:
        grid = make_grid()
        values = _interior_laplacian(grid, scheme)
        torch.testing.assert_close(values, torch.zeros_like(values))

    @pytest.mark.parametrize("scheme", _LINEAR)
    def test_constant_field_is_harmonic(self, scheme: LaplacianScheme) -> None:
        grid = make_grid()
        values = fvc_laplacian(linear_scalar_field(grid, slope=0.0), scheme)
        torch.testing.assert_close(values, torch.zeros_like(values))

    def test_harmonic_and_linear_agree_for_constant_diffusivity(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        """Harmonic face diffusivity equals the linear one when uniform."""
        field = linear_scalar_field(cartesian_grid)
        linear = laplacian(1.0, field, LaplacianScheme.GAUSS_LINEAR_CORRECTED)
        harmonic = laplacian(
            1.0, field, LaplacianScheme.GAUSS_HARMONIC_CORRECTED
        )
        torch.testing.assert_close(linear.diag, harmonic.diag)
        torch.testing.assert_close(linear.upper, harmonic.upper)

    @pytest.mark.parametrize("scheme", _LINEAR)
    def test_quadratic_profile_has_laplacian_two(
        self, scheme: LaplacianScheme
    ) -> None:
        """Interior cells of the orthogonal box recover ``d2(x^2)/dx2 = 2``."""
        grid = make_grid()
        values = _quadratic_laplacian(grid, scheme)
        torch.testing.assert_close(values, torch.full_like(values, 2.0))

    @pytest.mark.gpu
    @pytest.mark.parametrize("scheme", _LINEAR)
    def test_quadratic_profile_matches_cuda(
        self, scheme: LaplacianScheme
    ) -> None:
        assert_matches_cuda(_quadratic_laplacian, make_grid(), scheme)

    @pytest.mark.parametrize(
        ("scheme", "refined", "min_order", "max_error"),
        [
            (LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL, False, 1.9, 1e-3),
            (LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL, True, 0.9, 2e-3),
            (LaplacianScheme.GAUSS_LINEAR_CORRECTED, True, 1.9, 5e-4),
        ],
        ids=["uniform", "hanging-orthogonal", "hanging-corrected"],
    )
    def test_manufactured_solution_accuracy(
        self,
        scheme: LaplacianScheme,
        refined: bool,
        min_order: float,
        max_error: float,
    ) -> None:
        """At 2:1 faces only the corrected scheme requires second order."""
        coarse = _manufactured_error(16, scheme, refined=refined)
        fine = _manufactured_error(32, scheme, refined=refined)
        assert_refinement(
            coarse, fine, min_reduction=2**min_order, max_error=max_error
        )
