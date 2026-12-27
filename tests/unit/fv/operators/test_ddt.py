"""Time derivatives against the stationary-volume coefficients.

The order tests march ``dT/dt = d^2T/dx^2`` on a 16-cell rod from
``sin(pi x)`` and compare with ``expm(t V^-1 L) T0``, the exact
solution of the spatially discrete system, so only the time error
remains.  ``verifications/order/temporal_order`` runs the full study.
"""

from __future__ import annotations

import math

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.fields import (
    linear_scalar_field,
    uniform_patches,
    uniform_velocity,
)
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.operators.ddt import (
    CrankNicolsonMemory,
    DdtCorrMemory,
    ddt,
    ddt_corr,
    old_time_levels,
)
from gridfoam.fv.operators.flux import flux
from gridfoam.fv.operators.laplacian import laplacian
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import KrylovSolverConfig
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import (
    DdtScheme,
    DomainBoundaryPatch,
    LaplacianScheme,
    PreconditionerType,
    SolverType,
)
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import (
    DimensionMismatchError,
    dimArea,
    dimless,
    dimTime,
    dimVelocity,
)


def _archived(grid: AxisProjectedGrid, old: float, current: float) -> CellField:
    field = linear_scalar_field(grid, slope=0.0).with_name(field_name("T"))
    previous = torch.full(
        (grid.num_cells,), old, dtype=grid.dtype, device=grid.device
    )
    latest = torch.full(
        (grid.num_cells,), current, dtype=grid.dtype, device=grid.device
    )
    return field.with_data(previous).store_old_time(0.2).with_data(latest)


def _euler_diagonal(grid: AxisProjectedGrid) -> Tensor:
    return ddt(_archived(grid, 2.0, 5.0), 0.2, DdtScheme.EULER).diag


def _correction(grid: AxisProjectedGrid) -> Tensor:
    velocity = uniform_velocity(grid, (1.0, 0.0, 0.0)).store_old_time(0.1)
    phi = flux(velocity).store_old_time(0.1)
    return ddt_corr(velocity, phi, 0.1, DdtScheme.EULER).single


_T_END = 0.1
_ROD_EMPTY = (
    DomainBoundaryPatch.Y_MINUS,
    DomainBoundaryPatch.Y_PLUS,
    DomainBoundaryPatch.Z_MINUS,
    DomainBoundaryPatch.Z_PLUS,
)
_DIFFUSION = LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL
_TIGHT = KrylovSolverConfig(
    solver=SolverType.PCG,
    preconditioner=PreconditionerType.DIAGONAL,
    tolerance=1e-14,
    relTol=0.0,
    maxIter=500,
)


def _rod() -> CellField:
    """``sin(pi x)`` on a 16-cell rod with zero ends."""
    grid = make_grid((16, 1, 1), upper=(1.0, 0.1, 0.1), empty=_ROD_EMPTY)
    zero = torch.zeros((), dtype=grid.dtype)
    patches: dict[PatchName, DirichletBC | EmptyBC] = {
        DomainBoundaryPatch.X_MINUS: DirichletBC(zero),
        DomainBoundaryPatch.X_PLUS: DirichletBC(zero),
        **{patch: EmptyBC() for patch in _ROD_EMPTY},
    }
    data = torch.sin(math.pi * grid.cell_centers[:, 0])
    field = CellField(grid, data, dimless, name=field_name("T"))
    return correct_boundary(field.with_boundary_conditions(patches))


def _semi_discrete(field: CellField) -> Tensor:
    """``expm(t_end V^-1 L) T0``; zero boundary values keep ``L`` linear."""
    grid = field.grid
    matrix = laplacian(1.0, field, _DIFFUSION)
    identity = torch.eye(grid.num_cells, dtype=grid.dtype)
    columns = [matrix.multiply(unit) - matrix.source for unit in identity]
    operator = torch.stack(columns, dim=1) / grid.cell_volumes[:, None]
    return torch.linalg.matrix_exp(_T_END * operator) @ field.data


def _march(field: CellField, scheme: DdtScheme, steps: int) -> Tensor:
    """Advance ``ddt(T) - laplacian(T) = 0`` to ``_T_END``."""
    dt = _T_END / steps
    memory = (
        CrankNicolsonMemory() if scheme is DdtScheme.CRANK_NICOLSON else None
    )
    for _ in range(steps):
        field = field.store_old_time(dt, levels=old_time_levels(scheme))
        if memory is not None:
            memory = memory.advance(field, 1.0)
        matrix = ddt(field, dt, scheme, memory=memory) - laplacian(
            1.0, field, _DIFFUSION
        )
        values, performance = solve(matrix, _TIGHT)
        assert performance.converged
        field = correct_boundary(field.with_data(values))
    return field.data


class TestErrorHandling:
    """Steps, history and local rates the time scheme refuses."""

    @pytest.mark.parametrize("dt", [0.0, -1.0, math.inf])
    def test_nonpositive_or_infinite_step_raises(
        self, cartesian_grid: AxisProjectedGrid, dt: float
    ) -> None:
        field = linear_scalar_field(cartesian_grid)
        with pytest.raises(ValueError, match="finite and positive"):
            ddt(field, dt, DdtScheme.EULER)

    def test_euler_without_old_time_raises(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        with pytest.raises(ValueError, match="store_old_time"):
            ddt(linear_scalar_field(cartesian_grid), 0.1, DdtScheme.EULER)

    def test_local_euler_without_one_rate_per_cell_raises(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = _archived(cartesian_grid, 1.0, 2.0)
        with pytest.raises(ValueError, match="r_delta_t"):
            ddt(field, 0.1, DdtScheme.LOCAL_EULER)
        short = torch.ones(1, dtype=cartesian_grid.dtype)
        with pytest.raises(ValueError, match="one value per cell"):
            ddt(field, 0.1, DdtScheme.LOCAL_EULER, r_delta_t=short)

    def test_crank_nicolson_without_advanced_memory_raises(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = _archived(cartesian_grid, 1.0, 2.0)
        with pytest.raises(ValueError, match="history of its unknown"):
            ddt(field, 0.1, DdtScheme.CRANK_NICOLSON)
        with pytest.raises(ValueError, match="not advanced"):
            ddt(
                field,
                0.1,
                DdtScheme.CRANK_NICOLSON,
                memory=CrankNicolsonMemory(),
            )

    def test_crank_nicolson_coefficient_above_one_raises(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = _archived(cartesian_grid, 1.0, 2.0)
        with pytest.raises(ValueError, match="coefficient"):
            CrankNicolsonMemory().advance(field, 2.0)
        with pytest.raises(ValueError, match="coefficient"):
            ddt(
                field,
                0.1,
                DdtScheme.CRANK_NICOLSON,
                oc_coeff=2.0,
                memory=CrankNicolsonMemory().advance(field, 1.0),
            )

    def test_backward_correction_requires_matching_older_flux(self) -> None:
        velocity = uniform_velocity(make_grid(), (1.0, 0.0, 0.0))
        phi = flux(velocity).store_old_time(0.1)
        velocity = velocity.store_old_time(0.1).store_old_time(0.1, levels=2)
        with pytest.raises(ValueError, match="synchronized U/phi"):
            ddt_corr(velocity, phi, 0.1, DdtScheme.BACKWARD)
        with pytest.raises(ValueError, match="synchronized U/phi"):
            ddt_corr(
                velocity,
                phi.store_old_time(0.2, levels=2),
                0.1,
                DdtScheme.BACKWARD,
            )

    def test_local_correction_requires_cell_rates(self) -> None:
        velocity = uniform_velocity(make_grid(), (1.0, 0.0, 0.0))
        phi = flux(velocity).store_old_time(0.1)
        with pytest.raises(
            ValueError, match="localEuler ddtCorr needs r_delta_t"
        ):
            ddt_corr(
                velocity.store_old_time(0.1), phi, 0.1, DdtScheme.LOCAL_EULER
            )

    def test_ddt_corr_without_old_time_raises(self) -> None:
        grid = make_grid()
        phi = FaceField.zeros(
            grid, dimVelocity * dimArea, name=field_name("phi")
        )
        velocity = uniform_velocity(grid, (1.0, 0.0, 0.0))
        with pytest.raises(ValueError, match="store_old_time"):
            ddt_corr(velocity, phi, 0.1)
        with pytest.raises(ValueError, match="store_old_time"):
            ddt_corr(velocity.store_old_time(0.1), phi, 0.1)
        with pytest.raises(ValueError, match="store_old_time"):
            ddt_corr(velocity, phi.store_old_time(0.1), 0.1)

    def test_ddt_corr_of_tensor_field_raises(self) -> None:
        grid = make_grid()
        data = torch.zeros(
            grid.num_cells, 3, 3, dtype=grid.dtype, device=grid.device
        )
        tensor = CellField(grid, data, dimless, name=field_name("R"))
        value = torch.zeros(3, 3, dtype=grid.dtype, device=grid.device)
        patches = uniform_patches(grid, DirichletBC(value))
        tensor = correct_boundary(
            tensor.with_boundary_conditions(patches)
        ).store_old_time(0.1)
        area_flux = FaceField.zeros(grid, dimArea).store_old_time(0.1)
        with pytest.raises(ValueError, match="velocity"):
            ddt_corr(tensor, area_flux, 0.1)

    def test_ddt_corr_with_area_flux_raises_dimension_mismatch(self) -> None:
        grid = make_grid()
        velocity = uniform_velocity(grid, (1.0, 0.0, 0.0)).store_old_time(0.1)
        area_flux = FaceField.zeros(grid, dimArea).store_old_time(0.1)
        with pytest.raises(DimensionMismatchError):
            ddt_corr(velocity, area_flux, 0.1)


class TestNumerics:
    """Euler, backward and local rates from the cell volume."""

    @pytest.mark.parametrize("scheme", [DdtScheme.EULER, DdtScheme.BACKWARD])
    def test_one_stored_level_gives_euler_coefficients(
        self, cartesian_grid: AxisProjectedGrid, scheme: DdtScheme
    ) -> None:
        matrix = ddt(_archived(cartesian_grid, 2.0, 5.0), 0.2, scheme)
        volume = cartesian_grid.cell_volumes
        torch.testing.assert_close(matrix.diag, volume / 0.2)
        torch.testing.assert_close(matrix.source, volume * 2.0 / 0.2)

    def test_local_euler_uses_cell_rate(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        grid = cartesian_grid
        rate = torch.full(
            (grid.num_cells,), 4.0, dtype=grid.dtype, device=grid.device
        )
        matrix = ddt(
            _archived(grid, 2.0, 5.0),
            0.2,
            DdtScheme.LOCAL_EULER,
            r_delta_t=rate,
        )
        volume = grid.cell_volumes
        torch.testing.assert_close(matrix.diag, volume * 4.0)
        torch.testing.assert_close(matrix.source, volume * 4.0 * 2.0)

    def test_first_crank_nicolson_step_matches_euler(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = _archived(cartesian_grid, 2.0, 5.0)
        matrix = ddt(
            field,
            0.2,
            DdtScheme.CRANK_NICOLSON,
            memory=CrankNicolsonMemory().advance(field, 1.0),
        )
        volume = cartesian_grid.cell_volumes
        torch.testing.assert_close(matrix.diag, volume / 0.2)
        torch.testing.assert_close(matrix.source, volume * 2.0 / 0.2)

    def test_crank_nicolson_history_advances_once_per_stored_level(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = _archived(cartesian_grid, 2.0, 5.0)
        start = CrankNicolsonMemory()
        advanced = start.advance(field, 0.9)
        assert start.steps == 0
        assert advanced.steps == 1
        with pytest.raises(ValueError, match="already advanced"):
            advanced.advance(field, 0.9)
        later = field.store_old_time(0.2, levels=2)
        assert advanced.advance(later, 0.9).steps == 2

    def test_ddt_corr_memory_advances_once_per_step(self) -> None:
        grid = make_grid()
        velocity = uniform_velocity(grid, (1.0, 0.0, 0.0)).store_old_time(0.1)
        phi = flux(velocity).store_old_time(0.1)
        with pytest.raises(ValueError, match="requires its history"):
            ddt_corr(velocity, phi, 0.1, DdtScheme.CRANK_NICOLSON)
        memory = DdtCorrMemory().advance(velocity, phi, 0.9)
        assert memory.steps == 1
        with pytest.raises(ValueError, match="already advanced"):
            memory.advance(velocity, phi, 0.9)
        correction = ddt_corr(
            velocity,
            phi,
            0.1,
            DdtScheme.CRANK_NICOLSON,
            oc_coeff=0.9,
            memory=memory,
        ).single
        # The first Crank-Nicolson step is Euler.
        torch.testing.assert_close(correction, _correction(grid))
        later = velocity.store_old_time(0.1)
        with pytest.raises(ValueError, match="not advanced"):
            ddt_corr(
                later,
                phi.store_old_time(0.1),
                0.1,
                DdtScheme.CRANK_NICOLSON,
                oc_coeff=0.9,
                memory=memory,
            )

    def test_steady_state_is_zero_operator(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        matrix = ddt(
            linear_scalar_field(cartesian_grid), 0.2, DdtScheme.STEADY_STATE
        )
        torch.testing.assert_close(matrix.diag, torch.zeros_like(matrix.diag))

    @pytest.mark.parametrize(
        ("scheme", "levels"),
        [(DdtScheme.STEADY_STATE, 0), (DdtScheme.BACKWARD, 2)],
    )
    def test_old_time_levels_match_scheme_history(
        self, scheme: DdtScheme, levels: int
    ) -> None:
        assert old_time_levels(scheme) == levels

    def test_backward_correction_uses_both_flux_mismatches(self) -> None:
        velocity = uniform_velocity(make_grid(), (1.0, 1.0, 0.0))
        base = flux(velocity)
        phi = base.scale(1.5).store_old_time(0.1)
        phi = phi.with_single(2 * base.single).store_old_time(0.1, levels=2)
        velocity = velocity.store_old_time(0.1).store_old_time(0.1, levels=2)
        result = ddt_corr(velocity, phi, 0.1, DdtScheme.BACKWARD)
        assert result.dimension == phi.dimension / dimTime
        # Coupling is 1/2. The two mismatches are base and base/2.
        expected = 0.5 * (2 - 0.5 * 0.5) * base.single / 0.1
        torch.testing.assert_close(result.single, expected)

    def test_local_correction_interpolates_the_cell_rates(self) -> None:
        grid = make_grid()
        velocity = uniform_velocity(grid, (1.0, 1.0, 0.0))
        base = flux(velocity)
        phi = base.scale(2.0).store_old_time(0.1)
        rate = 1 + grid.cell_centers[:, 0]
        result = ddt_corr(
            velocity.store_old_time(0.1),
            phi,
            0.1,
            DdtScheme.LOCAL_EULER,
            r_delta_t=rate,
        )
        face_rate = 1 + grid.face_centers[grid.internal.single_idx, 0]
        torch.testing.assert_close(result.single, 0.5 * base.single * face_rate)
        torch.testing.assert_close(
            result.domain, torch.zeros_like(result.domain)
        )

    def test_steady_correction_needs_no_history(self) -> None:
        velocity = uniform_velocity(make_grid(), (1.0, 0.0, 0.0))
        result = ddt_corr(velocity, flux(velocity), 0.1, DdtScheme.STEADY_STATE)
        torch.testing.assert_close(
            result.pack(), torch.zeros_like(result.pack())
        )

    def test_consistent_flux_has_zero_correction(self) -> None:
        correction = _correction(make_grid())
        torch.testing.assert_close(correction, torch.zeros_like(correction))

    @pytest.mark.gpu
    def test_euler_diagonal_matches_cuda(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        assert_matches_cuda(_euler_diagonal, cartesian_grid)

    @pytest.mark.gpu
    def test_flux_correction_matches_cuda(self) -> None:
        assert_matches_cuda(_correction, make_grid())

    @pytest.mark.parametrize(
        ("scheme", "formal"),
        [
            (DdtScheme.EULER, 1),
            (DdtScheme.BACKWARD, 2),
            (DdtScheme.CRANK_NICOLSON, 2),
        ],
    )
    def test_scheme_reaches_its_formal_order(
        self, scheme: DdtScheme, formal: int
    ) -> None:
        """Halving ``dt`` from 0.005 divides the error by ``2 ** formal``."""
        field = _rod()
        reference = _semi_discrete(field)
        coarse, fine = (
            float((_march(field, scheme, steps) - reference).abs().max())
            for steps in (20, 40)
        )
        assert math.log2(coarse / fine) > formal - 0.1
