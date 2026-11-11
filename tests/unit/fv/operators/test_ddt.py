"""Time derivatives against the stationary-volume coefficients."""

from __future__ import annotations

import math

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.fields import linear_scalar_field
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.operators.ddt import (
    CrankNicolsonMemory,
    ddt,
    ddt_corr,
    old_time_levels,
)
from gridfoam.fv.operators.flux import flux
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import DdtScheme
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import (
    DimensionMismatchError,
    dimArea,
    dimless,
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


def _unit_velocity(grid: AxisProjectedGrid) -> CellField:
    data = torch.zeros(grid.num_cells, 3, dtype=grid.dtype, device=grid.device)
    data[:, 0] = 1.0
    field = CellField(grid, data, dimVelocity, name=field_name("U"))
    value = torch.tensor([1.0, 0.0, 0.0], dtype=grid.dtype, device=grid.device)
    patches: dict[PatchName, DirichletBC | EmptyBC] = {}
    for name, blocks in grid.patches.items():
        if not blocks:
            continue
        if all(block.Sf.abs().sum() == 0 for block in blocks):
            patches[name] = EmptyBC()
        else:
            patches[name] = DirichletBC(value)
    return correct_boundary(field.with_boundary_conditions(patches))


def _correction(grid: AxisProjectedGrid) -> Tensor:
    velocity = _unit_velocity(grid).store_old_time(0.1)
    phi = flux(velocity).store_old_time(0.1)
    return ddt_corr(velocity, phi, 0.1, DdtScheme.EULER).single


class TestErrorHandling:
    """Steps, history and local rates the time scheme refuses."""

    @pytest.mark.parametrize("dt", [0.0, -1.0, math.inf])
    def test_nonpositive_step_is_rejected(
        self, cartesian_grid: AxisProjectedGrid, dt: float
    ) -> None:
        field = linear_scalar_field(cartesian_grid)
        with pytest.raises(ValueError, match="finite and positive"):
            ddt(field, dt, DdtScheme.EULER)

    def test_euler_requires_old_time(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        with pytest.raises(ValueError, match="store_old_time"):
            ddt(linear_scalar_field(cartesian_grid), 0.1, DdtScheme.EULER)

    def test_local_euler_requires_one_rate_per_cell(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = _archived(cartesian_grid, 1.0, 2.0)
        with pytest.raises(ValueError, match="r_delta_t"):
            ddt(field, 0.1, DdtScheme.LOCAL_EULER)
        short = torch.ones(1, dtype=cartesian_grid.dtype)
        with pytest.raises(ValueError, match="one value per cell"):
            ddt(field, 0.1, DdtScheme.LOCAL_EULER, r_delta_t=short)

    def test_crank_nicolson_coefficient_and_memory(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = _archived(cartesian_grid, 1.0, 2.0)
        with pytest.raises(ValueError, match="persistent memory"):
            ddt(field, 0.1, DdtScheme.CRANK_NICOLSON)
        with pytest.raises(ValueError, match="coefficient"):
            ddt(
                field,
                0.1,
                DdtScheme.CRANK_NICOLSON,
                oc_coeff=2.0,
                memory=CrankNicolsonMemory(),
            )

    def test_unknown_scheme_is_rejected(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = _archived(cartesian_grid, 1.0, 2.0)
        with pytest.raises(ValueError, match="Unknown ddt scheme"):
            ddt(field, 0.1, "missing")  # type: ignore[arg-type]

    def test_flux_correction_checks_history_and_rank(self) -> None:
        grid = make_grid()
        velocity = _unit_velocity(grid)
        phi = FaceField.zeros(
            grid, dimVelocity * dimArea, name=field_name("phi")
        )
        with pytest.raises(ValueError, match="store_old_time"):
            ddt_corr(velocity, phi, 0.1)
        data = torch.zeros(
            grid.num_cells, 3, 3, dtype=grid.dtype, device=grid.device
        )
        tensor = CellField(grid, data, dimless, name=field_name("R"))
        value = torch.zeros(3, 3, dtype=grid.dtype, device=grid.device)
        patches: dict[PatchName, DirichletBC | EmptyBC] = {}
        for name, blocks in grid.patches.items():
            if not blocks:
                continue
            if all(block.Sf.abs().sum() == 0 for block in blocks):
                patches[name] = EmptyBC()
            else:
                patches[name] = DirichletBC(value)
        tensor = correct_boundary(
            tensor.with_boundary_conditions(patches)
        ).store_old_time(0.1)
        area_flux = FaceField.zeros(grid, dimArea).store_old_time(0.1)
        with pytest.raises(ValueError, match="velocity"):
            ddt_corr(tensor, area_flux, 0.1)
        with pytest.raises(DimensionMismatchError):
            ddt_corr(velocity.store_old_time(0.1), area_flux, 0.1)


class TestNumerics:
    """Euler, backward and local rates from the cell volume."""

    @pytest.mark.parametrize("scheme", [DdtScheme.EULER, DdtScheme.BACKWARD])
    def test_one_stored_level_is_euler(
        self, cartesian_grid: AxisProjectedGrid, scheme: DdtScheme
    ) -> None:
        matrix = ddt(_archived(cartesian_grid, 2.0, 5.0), 0.2, scheme)
        volume = cartesian_grid.cell_volumes
        torch.testing.assert_close(matrix.diag, volume / 0.2)
        torch.testing.assert_close(matrix.source, volume * 2.0 / 0.2)

    def test_local_euler_uses_the_cell_rate(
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
        matrix = ddt(
            _archived(cartesian_grid, 2.0, 5.0),
            0.2,
            DdtScheme.CRANK_NICOLSON,
            memory=CrankNicolsonMemory(),
        )
        volume = cartesian_grid.cell_volumes
        torch.testing.assert_close(matrix.diag, volume / 0.2)
        torch.testing.assert_close(matrix.source, volume * 2.0 / 0.2)

    def test_steady_state_is_zero(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        matrix = ddt(
            linear_scalar_field(cartesian_grid), 0.2, DdtScheme.STEADY_STATE
        )
        torch.testing.assert_close(matrix.diag, torch.zeros_like(matrix.diag))
        assert old_time_levels(DdtScheme.STEADY_STATE) == 0
        assert old_time_levels(DdtScheme.BACKWARD) == 2

    def test_consistent_flux_needs_no_correction(self) -> None:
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
