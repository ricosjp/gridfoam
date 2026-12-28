"""Pressure null spaces and flux balance on either side of an IBM wall."""

import logging
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import immersed_plane_grid, make_grid
from tests.helpers.matrices import dense_ldu
from torch import Tensor

from gridfoam.algorithm.support.phi import adjust_phi
from gridfoam.algorithm.support.poisson import PoissonConstraints
from gridfoam.algorithm.support.regions import PressureRegions
from gridfoam.boundary.conditions.basic import DirichletBC, ZeroGradientBC
from gridfoam.boundary.conditions.flow import InletOutletBC
from gridfoam.boundary.correct import correct_boundary, correct_inlet_outlet
from gridfoam.core.fields import CellField, FaceField, require_boundary
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.operators.div import gauss_div
from gridfoam.fv.operators.laplacian import laplacian
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.solve import solve
from gridfoam.meta.config.fvsolution import parse_solver_config
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.enums import LaplacianScheme, SolverType
from gridfoam.utils.dimensions import (
    dimKinematicPressure,
    dimVelocity,
    dimVolumetricFlux,
)


def _pressure(grid: AxisProjectedGrid, *, outlet: bool = False) -> CellField:
    return correct_boundary(
        CellField.zeros(
            grid,
            dimKinematicPressure,
            boundary_conditions={
                name: DirichletBC(torch.tensor(2.0))
                if outlet and name == Patch.X_PLUS
                else ZeroGradientBC()
                for name in grid.patches
            },
        )
    )


@pytest.mark.parametrize("outlet", [False, True])
def test_reference_per_unanchored_region(
    tmp_path: Path, outlet: bool, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="gridfoam.algorithm.support.regions")
    grid = immersed_plane_grid(tmp_path, 8, 0.30)
    pressure = _pressure(grid, outlet=outlet)
    matrix = laplacian(1.0, pressure, LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL)
    dense = dense_ldu(LduSystem.from_matrix(matrix))
    assert torch.linalg.matrix_rank(dense) == (7 if outlet else 6)
    left = grid.cell_centers[:, 0] < 0.5
    chosen = int(left.nonzero()[1, 0])
    if not outlet:
        one = matrix.with_reference(chosen, 3.0)
        assert (
            torch.linalg.matrix_rank(dense_ldu(LduSystem.from_matrix(one))) == 7
        )
    ref = (
        PressureRegions.from_field(pressure).reference(None, None, "p")
        if outlet
        else PressureRegions.from_field(pressure).reference(chosen, 3.0, "p")
    )
    assert ref is not None
    automatic = ref.cells[ref.values == 0.0].tolist()
    assert f"Automatic p reference = 0 at cells {automatic}" in caplog.text
    pinned = matrix.with_reference(ref.cells, ref.values)
    assert (
        torch.linalg.matrix_rank(dense_ldu(LduSystem.from_matrix(pinned))) == 8
    )
    solver = parse_solver_config({"solver": "PCG", "tolerance": 1.0e-12})
    values, _ = solve(pinned, solver)
    torch.testing.assert_close(
        values[left], torch.full_like(values[left], 0.0 if outlet else 3.0)
    )
    torch.testing.assert_close(
        values[~left], torch.full_like(values[~left], 2.0 if outlet else 0.0)
    )


def test_pressure_inlet_outlet_on_inflow_fixes_the_region(
    tmp_path: Path,
) -> None:
    grid = immersed_plane_grid(tmp_path, 8, 0.30)
    pressure = _pressure(grid, outlet=True)
    assert pressure.boundary is not None
    conditions = dict(pressure.boundary.patches)
    conditions[Patch.X_MINUS] = InletOutletBC(grid.cell_volumes.new_tensor(3.0))
    pressure = pressure.with_boundary_conditions(conditions)
    phi = FaceField.zeros(grid, dimVolumetricFlux)
    domain = phi.domain.clone()
    inlet = grid.patches[Patch.X_MINUS][0]
    top = grid.patches[Patch.Y_PLUS][0]
    # A balanced flux through two faces of the same cell.
    domain[inlet.idx] = -0.1
    domain[top.idx[top.adj_cells == inlet.adj_cells[0]]] = 0.1
    phi = replace(phi, domain=domain)
    assert not gauss_div(grid, phi).any()
    pressure = correct_inlet_outlet(pressure, phi)
    regions = PressureRegions.from_field(pressure)
    raw = laplacian(1.0, pressure)
    matrix = PoissonConstraints(regions.reference(None, None, "p"), phi).apply(
        raw, require_boundary(pressure)
    )
    cfg = parse_solver_config({"solver": "PCG", "tolerance": 1e-9})
    x, perf = solve(matrix, cfg)
    assert perf.converged
    expected = torch.where(grid.cell_centers[:, 0] < 0.5, 3.0, 2.0).to(x)
    torch.testing.assert_close(x, expected)


def test_singleton_references_preserve_gradient(tmp_path: Path) -> None:
    grid = immersed_plane_grid(tmp_path, 2, 0.30)
    matrix = laplacian(1.0, _pressure(grid))
    assert not matrix.diag.any()
    indices = torch.arange(2)
    values = torch.tensor([3.0, 4.0], dtype=grid.dtype, requires_grad=True)
    solver = parse_solver_config({"solver": "PCG", "tolerance": 1.0e-12})

    def pinned(levels: Tensor) -> Tensor:
        return solve(matrix.with_reference(indices, levels), solver)[0]

    torch.testing.assert_close(pinned(values), values)
    assert torch.autograd.gradcheck(pinned, (values,))
    bad = matrix.add_source(torch.ones_like(values))
    with pytest.raises(ValueError, match="isolated"):
        bad.with_reference(indices, values)


def test_mismatch_cannot_cancel_across_wall(tmp_path: Path) -> None:
    grid = immersed_plane_grid(tmp_path, 8, 0.30)
    velocity = CellField.zeros(
        grid,
        dimVelocity,
        (3,),
        boundary_conditions={
            name: DirichletBC(torch.zeros(3)) for name in grid.patches
        },
    )
    phi = FaceField.zeros(grid, dimVolumetricFlux)
    domain = phi.domain.clone()
    domain[grid.patches[Patch.X_MINUS][0].idx] = -1.0
    domain[grid.patches[Patch.X_PLUS][0].idx] = 1.0
    for outlet in (False, True):
        with pytest.raises(ValueError, match="continuity error in component"):
            adjust_phi(
                replace(phi, domain=domain),
                velocity,
                PressureRegions.from_field(_pressure(grid, outlet=outlet)),
            )


def test_flux_and_derivatives_stay_in_their_region(tmp_path: Path) -> None:
    grid = immersed_plane_grid(tmp_path, 8, 0.30)
    velocity = CellField.zeros(
        grid,
        dimVelocity,
        (3,),
        boundary_conditions={name: ZeroGradientBC() for name in grid.patches},
    )
    phi = FaceField.zeros(grid, dimVolumetricFlux)
    bottom, top = grid.patches[Patch.Y_MINUS][0], grid.patches[Patch.Y_PLUS][0]
    pressure = _pressure(grid)
    part = grid.components.labels

    def outflow(rates: Tensor) -> Tensor:
        domain = phi.domain.clone()
        domain[bottom.idx] = -rates[part[bottom.adj_cells]]
        domain[top.idx] = 1.0
        adjusted, _ = adjust_phi(
            replace(phi, domain=domain),
            velocity,
            PressureRegions.from_field(pressure),
        )
        return adjusted.on_patch(top)

    rates = torch.tensor([2.0, 3.0], dtype=grid.dtype, requires_grad=True)
    torch.testing.assert_close(outflow(rates), rates[part[top.adj_cells]])
    assert torch.autograd.gradcheck(outflow, (rates,))


@pytest.mark.parametrize("method", list(SolverType))
def test_large_region_cannot_hide_an_unsolved_pocket(
    tmp_path: Path, method: SolverType
) -> None:
    grid = immersed_plane_grid(tmp_path, 8, 0.30)
    pressure = _pressure(grid)
    raw = laplacian(1.0, pressure)
    reference = PressureRegions.from_field(pressure).reference(0, 0.0, "p")
    matrix = PoissonConstraints(reference).apply(
        raw, require_boundary(pressure)
    )
    assert raw.residual_regions is None
    assert matrix.residual_regions is grid.components
    system = LduSystem.from_matrix(matrix)
    # An exact, high-amplitude solution on one side and a missing pressure
    # profile on the other. Only the small block still needs a solve.
    cells = torch.arange(grid.num_cells)
    side = grid.components.labels == 0
    profile = torch.where(cells % 2 == 0, 1.0, -1.0).to(grid.dtype)
    guess = torch.where(side, 1e10 * profile, 0.0)
    target = torch.where(side, guess, profile)
    matrix = replace(matrix, source=system.amul(target))
    config = parse_solver_config({"solver": method, "tolerance": 1e-8})
    _, global_result = solve(
        replace(matrix, residual_regions=None), config, guess
    )
    assert global_result.components[0].n_iterations == 0
    solution, result = solve(matrix, config, guess)
    assert result.converged and result.components[0].n_iterations > 0
    assert len(result.components[0].regions) == 2
    torch.testing.assert_close(solution, target, atol=1e-6, rtol=1e-12)


def test_region_normalization_in_forward_and_adjoint(tmp_path: Path) -> None:
    grid = immersed_plane_grid(tmp_path, 8, 0.30)
    pressure = _pressure(grid)
    reference = PressureRegions.from_field(pressure).reference(0, 0.0, "p")
    matrix = PoissonConstraints(reference).apply(
        laplacian(1.0, pressure), require_boundary(pressure)
    )
    dense = dense_ldu(LduSystem.from_matrix(matrix))
    cells = grid.cell_centers[:, 0]
    levels = torch.where(cells < 0.5, 1.0, 1e-4)
    source = (cells * levels).requires_grad_()
    solver = parse_solver_config({"solver": "PCG", "tolerance": 1e-11})
    solution, _ = solve(replace(matrix, source=source), solver)
    weights = (cells + 1.0) / levels
    (derivative,) = torch.autograd.grad(solution @ weights, source)
    torch.testing.assert_close(solution, torch.linalg.solve(dense, source))
    torch.testing.assert_close(derivative, torch.linalg.solve(dense.T, weights))


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]
)
@pytest.mark.parametrize("fixed", [False, True], ids=["adjustable", "fixed"])
def test_float32_singleton_balance(device: str, fixed: bool) -> None:
    """Rounding in outflow scaling or divergence must not shift the gauge."""
    grid = make_grid((1, 1, 1), empty=(), dtype=torch.float32).to(device)
    pressure = _pressure(grid)
    regions = PressureRegions.from_field(pressure)
    empty = FaceField.zeros(grid, dimVolumetricFlux)
    if fixed:
        # Four half-ulp fluxes are lost when added to 1 in float32.
        eps = torch.finfo(grid.dtype).eps
        rates = empty.domain.new_tensor([1.0, *([eps / 2] * 4), -1.0 - 3 * eps])
        condition = DirichletBC(empty.domain.new_zeros(3))
    else:
        rates = empty.domain.new_tensor([-0.6, 0.6, 0.6, 0.9, 0.1, 0.1])
        condition = ZeroGradientBC()
    velocity = CellField.zeros(
        grid,
        dimVelocity,
        (3,),
        boundary_conditions=dict.fromkeys(grid.patches, condition),
    )
    phi, _ = adjust_phi(replace(empty, domain=rates), velocity, regions)
    assert phi.domain.dtype == grid.dtype
    source = grid.cell_volumes * gauss_div(grid, phi)
    pinned = PoissonConstraints(regions.reference(0, 3.0, "p"), phi).apply(
        laplacian(1.0, pressure).add_source(source), require_boundary(pressure)
    )
    assert (pinned.source / pinned.diag).tolist() == [3.0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_singleton_accepts_rounding_but_not_imbalance(
    tmp_path: Path, dtype: torch.dtype
) -> None:
    """Balanced fluxes of a one-cell region rarely sum to exactly zero."""
    grid = immersed_plane_grid(tmp_path, 2, 0.30, dtype=dtype)
    pressure = _pressure(grid)
    regions = PressureRegions.from_field(pressure)
    reference = regions.reference(0, 3.0, "p")
    velocity = CellField.zeros(
        grid,
        dimVelocity,
        (3,),
        boundary_conditions={name: ZeroGradientBC() for name in grid.patches},
    )
    empty = FaceField.zeros(grid, dimVolumetricFlux)
    sides = (Patch.Y_MINUS, Patch.X_MINUS, Patch.Y_PLUS, Patch.X_PLUS)
    domain = empty.domain.clone()
    # The two outlets on the right split a flow of 0.1 in the ratio 1:3.
    for name, rate in zip(sides, (-0.1, -0.2, 0.1, 0.3), strict=True):
        domain[grid.patches[name][0].idx] = rate
    phi, _ = adjust_phi(replace(empty, domain=domain), velocity, regions)
    source = grid.cell_volumes * gauss_div(grid, phi)
    assert source.any()
    matrix = laplacian(1.0, pressure).add_source(source)
    pinned = PoissonConstraints(reference, phi).apply(
        matrix, require_boundary(pressure)
    )
    assert (pinned.source / pinned.diag).tolist() == [3.0, 0.0]

    domain = phi.domain.clone()
    domain[grid.patches[Patch.Y_MINUS][0].idx] *= 1.001
    leaking = replace(phi, domain=domain)
    matrix = laplacian(1.0, pressure).add_source(
        grid.cell_volumes * gauss_div(grid, leaking)
    )
    with pytest.raises(ValueError, match="isolated"):
        PoissonConstraints(reference, leaking).apply(
            matrix, require_boundary(pressure)
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("outlet", [False, True])
@pytest.mark.parametrize(("leak", "accepted"), [(1e-18, True), (1e-6, False)])
def test_stagnant_region_ignores_only_rounding_noise(
    tmp_path: Path,
    dtype: torch.dtype,
    outlet: bool,
    leak: float,
    accepted: bool,
) -> None:
    """Varying another region's throughflow must not change the decision."""
    grid = immersed_plane_grid(tmp_path, 10, 0.30, dtype=dtype)
    velocity = CellField.zeros(
        grid,
        dimVelocity,
        (3,),
        boundary_conditions={
            name: DirichletBC(torch.zeros(3)) for name in grid.patches
        },
    )
    pressure = _pressure(grid, outlet=outlet)
    regions = PressureRegions.from_field(pressure)
    phi = FaceField.zeros(grid, dimVolumetricFlux)
    domain = phi.domain.clone()
    bottom, top = grid.patches[Patch.Y_MINUS][0], grid.patches[Patch.Y_PLUS][0]
    pocket = grid.components.labels[bottom.adj_cells] == 0
    domain[bottom.idx[pocket][0]] = -leak
    for rate in (0.0, 0.8, 1.0, 1e6):
        domain[bottom.idx[~pocket]] = -rate
        domain[top.idx[grid.components.labels[top.adj_cells] == 1]] = rate
        phi = replace(phi, domain=domain)
        if accepted:
            adjusted, _ = adjust_phi(phi, velocity, regions)
            torch.testing.assert_close(adjusted.domain, domain, rtol=0, atol=0)
        else:
            with pytest.raises(
                ValueError, match="continuity error in component 0"
            ):
                adjust_phi(phi, velocity, regions)
    strict = PressureRegions.from_field(pressure, absolute_flux_tolerance=0.0)
    with pytest.raises(ValueError, match="continuity error in component 0"):
        adjust_phi(phi, velocity, strict)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_singleton_tolerance_is_local_and_configurable(
    tmp_path: Path, dtype: torch.dtype
) -> None:
    grid = immersed_plane_grid(tmp_path, 2, 0.30, dtype=dtype)
    pressure = _pressure(grid)
    phi = FaceField.zeros(grid, dimVolumetricFlux)
    domain = phi.domain.clone()
    bottom, top = grid.patches[Patch.Y_MINUS][0], grid.patches[Patch.Y_PLUS][0]
    domain[bottom.idx] = domain.new_tensor([-1e-6, -1e11])
    domain[top.idx] = domain.new_tensor([0.0, 1e11])
    phi = replace(phi, domain=domain)
    matrix = laplacian(1.0, pressure).add_source(
        grid.cell_volumes * gauss_div(grid, phi)
    )
    boundary = require_boundary(pressure)
    ref = PressureRegions.from_field(pressure).reference(0, 3.0, "p")
    with pytest.raises(ValueError, match="isolated"):
        PoissonConstraints(ref, phi).apply(matrix, boundary)
    regions = PressureRegions.from_field(pressure, absolute_flux_tolerance=2e-6)
    pinned = PoissonConstraints(regions.reference(0, 3.0, "p"), phi).apply(
        matrix, boundary
    )
    assert (pinned.source / pinned.diag).tolist() == [3.0, 0.0]


@pytest.mark.gpu
def test_fixed_pressure_regions_match_cuda(tmp_path: Path) -> None:
    def unanchored(grid: AxisProjectedGrid) -> Tensor:
        pressure = _pressure(grid, outlet=True)
        return PressureRegions.from_field(pressure).unanchored

    grid = immersed_plane_grid(tmp_path, 8, 0.30)
    assert unanchored(grid).tolist() == [True, False]
    assert_matches_cuda(unanchored, grid)
