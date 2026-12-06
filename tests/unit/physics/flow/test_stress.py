"""Explicit viscous and Reynolds stress divergences."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.fields import interior_mask
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.field_names import FieldName
from gridfoam.physics.flow.stress import (
    reynolds_divergence,
    viscous_stress_divergence,
)
from gridfoam.utils.dimensions import dimVelocity, dimViscosity

DTYPE = torch.float64


def _velocity(
    grid: IGrid,
    data: Tensor,
    face_values: dict[PatchName, Tensor] | None = None,
) -> CellField:
    """Velocity with the given Dirichlet patches and zero-gradient rest."""
    values = {} if face_values is None else face_values
    conditions: dict[PatchName, BoundaryCondition] = {}
    for name in grid.patches:
        if name in (Patch.Z_MINUS, Patch.Z_PLUS):
            conditions[name] = EmptyBC()
        elif name in values:
            conditions[name] = DirichletBC(values[name])
        else:
            conditions[name] = ZeroGradientBC()
    return correct_boundary(
        CellField(
            grid, data, dimVelocity, name=FieldName("U")
        ).with_boundary_conditions(conditions)
    )


def _vector(x: float) -> Tensor:
    return torch.tensor([x, 0.0, 0.0], dtype=DTYPE)


def _quadratic_velocity(grid: IGrid) -> CellField:
    """``U = (x^2, 0, 0)`` with exact Dirichlet values on the x faces."""
    data = torch.zeros(grid.num_cells, 3, dtype=DTYPE, device=grid.device)
    data[:, 0] = grid.cell_centers[:, 0] ** 2
    return _velocity(
        grid, data, {Patch.X_MINUS: _vector(0.0), Patch.X_PLUS: _vector(1.0)}
    )


def _nu(grid: IGrid, value: float) -> CellField:
    """Uniform viscosity with zero-gradient patches."""
    return correct_boundary(
        CellField.uniform(
            grid,
            value,
            dimViscosity,
            name=FieldName("nu"),
            boundary_conditions={
                name: ZeroGradientBC() for name in grid.patches
            },
        )
    )


def _core_mask(grid: IGrid) -> Tensor:
    """Cells two layers away from every x and y wall of the 8x8 grid."""
    x, y = grid.cell_centers[:, 0], grid.cell_centers[:, 1]
    return (x > 0.3) & (x < 0.7) & (y > 0.3) & (y < 0.7)


class TestErrorHandling:
    def test_vector_viscosity_field_is_rejected(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        nu = CellField.zeros(
            grid, dimViscosity, component_shape=(3,), name=FieldName("nu")
        )
        with pytest.raises(ValueError, match="nuEff must be a scalar field"):
            viscous_stress_divergence(_quadratic_velocity(grid), nu, schemes)

    @pytest.mark.parametrize(
        "shape", [(16, 3), (15, 3, 3), (16, 3, 2), (16, 9)]
    )
    @pytest.mark.untyped_input
    def test_reynolds_stress_with_a_wrong_shape_is_rejected(
        self, schemes: FvDiscretization, shape: tuple[int, ...]
    ) -> None:
        grid = make_grid()
        with pytest.raises(ValueError, match="reynolds_stress must have shape"):
            reynolds_divergence(
                _quadratic_velocity(grid),
                torch.zeros(shape, dtype=DTYPE),
                schemes,
            )


class TestNumerics:
    def test_uniform_shear_has_no_net_viscous_force(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        data = torch.zeros(grid.num_cells, 3, dtype=DTYPE)
        data[:, 0] = 2.0 * grid.cell_centers[:, 1]
        velocity = _velocity(
            grid,
            data,
            {
                Patch.Y_MINUS: _vector(0.0),
                Patch.Y_PLUS: _vector(2.0),
            },
        )
        matrix = viscous_stress_divergence(
            velocity, _nu(velocity.grid, 0.7), schemes
        )
        torch.testing.assert_close(
            matrix.source, torch.zeros_like(matrix.source)
        )

    def test_viscous_stress_matrix_has_no_implicit_part(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        matrix = viscous_stress_divergence(
            _quadratic_velocity(grid), _nu(grid, 1.0), schemes
        )
        torch.testing.assert_close(matrix.D(), torch.zeros_like(matrix.D()))

    @pytest.mark.parametrize("nu", [0.5, 1.0, 3.0])
    def test_viscous_source_is_minus_volume_times_the_divergence(
        self, schemes: FvDiscretization, nu: float
    ) -> None:
        # div(nu*dev2(T(grad U))) for U = (x^2, 0, 0) is (2/3) nu x-hat.
        grid = make_grid((8, 8, 1))
        matrix = viscous_stress_divergence(
            _quadratic_velocity(grid), _nu(grid, nu), schemes
        )
        mask = _core_mask(grid)
        expected = torch.zeros(int(mask.sum()), 3, dtype=DTYPE)
        expected[:, 0] = -grid.cell_volumes[mask] * (2.0 / 3.0) * nu
        torch.testing.assert_close(matrix.source[mask], expected)

    def test_variable_viscosity_adds_its_gradient_term(
        self, schemes: FvDiscretization
    ) -> None:
        # nu = 1 + x gives div = nu*(2/3) + dnu/dx * (2x/3), x-component.
        grid = make_grid((8, 8, 1))
        x = grid.cell_centers[:, 0]
        nu = CellField(grid, 1.0 + x, dimViscosity, name=FieldName("nu"))
        matrix = viscous_stress_divergence(
            _quadratic_velocity(grid), nu, schemes
        )
        mask = _core_mask(grid)
        # d/dx[(1 + x) * 2x/3] = 2/3 + 4x/3
        expected = -grid.cell_volumes[mask] * (2.0 / 3.0 + 4.0 * x[mask] / 3.0)
        torch.testing.assert_close(
            matrix.source[mask, 0], expected, rtol=0.0, atol=1e-3
        )

    def test_rigid_rotation_has_no_viscous_stress_divergence(
        self, schemes: FvDiscretization
    ) -> None:
        # Rigid rotation has an antisymmetric gradient: dev2(T(grad)) = T.
        # Its divergence vanishes for a constant gradient.
        grid = make_grid((8, 8, 1))
        x, y = grid.cell_centers[:, 0], grid.cell_centers[:, 1]
        data = torch.zeros(grid.num_cells, 3, dtype=DTYPE)
        data[:, 0], data[:, 1] = -y, x
        velocity = _velocity(grid, data)
        matrix = viscous_stress_divergence(
            velocity, _nu(velocity.grid, 1.0), schemes
        )
        mask = _core_mask(grid)
        torch.testing.assert_close(
            matrix.source[mask], torch.zeros_like(matrix.source[mask])
        )

    @pytest.mark.gpu
    def test_viscous_divergence_matches_cuda(
        self, schemes: FvDiscretization
    ) -> None:
        def run(grid: IGrid) -> Tensor:
            return viscous_stress_divergence(
                _quadratic_velocity(grid), _nu(grid, 1.3), schemes
            ).source

        assert_matches_cuda(run, make_grid((8, 8, 1)))

    def test_reynolds_divergence_is_volume_times_the_divergence(
        self, schemes: FvDiscretization
    ) -> None:
        # R_xx = x gives div(R) = x-hat in cells away from the walls.
        grid = make_grid()
        stress = torch.zeros(grid.num_cells, 3, 3, dtype=DTYPE)
        stress[:, 0, 0] = grid.cell_centers[:, 0]
        matrix = reynolds_divergence(_quadratic_velocity(grid), stress, schemes)
        mask = interior_mask(grid)
        expected = torch.zeros(int(mask.sum()), 3, dtype=DTYPE)
        expected[:, 0] = grid.cell_volumes[mask]
        torch.testing.assert_close(matrix.source[mask], expected)

    def test_reynolds_divergence_has_the_opposite_sign_of_the_viscous_one(
        self, schemes: FvDiscretization
    ) -> None:
        # Both operators measure the same field when R = nu*dev2(T(grad U)).
        grid = make_grid((8, 8, 1))
        velocity = _quadratic_velocity(grid)
        gradient = torch.zeros(grid.num_cells, 3, 3, dtype=DTYPE)
        gradient[:, 0, 0] = 2.0 * grid.cell_centers[:, 0]
        trace = gradient[:, 0, 0]
        stress = gradient.transpose(-1, -2) - (2.0 / 3.0) * trace[
            :, None, None
        ] * torch.eye(3, dtype=DTYPE)
        viscous = viscous_stress_divergence(
            velocity, _nu(velocity.grid, 1.0), schemes
        ).source
        reynolds = reynolds_divergence(velocity, stress, schemes).source
        mask = _core_mask(grid)
        torch.testing.assert_close(reynolds[mask], -viscous[mask])

    def test_reynolds_stress_is_cast_to_the_velocity_dtype(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        stress = torch.zeros(grid.num_cells, 3, 3, dtype=torch.float32)
        matrix = reynolds_divergence(_quadratic_velocity(grid), stress, schemes)
        assert matrix.source.dtype == DTYPE
        torch.testing.assert_close(
            matrix.source, torch.zeros_like(matrix.source)
        )

    @pytest.mark.gpu
    def test_reynolds_divergence_matches_cuda(
        self, schemes: FvDiscretization
    ) -> None:
        def run(grid: IGrid) -> Tensor:
            stress = torch.zeros(
                grid.num_cells, 3, 3, dtype=DTYPE, device=grid.device
            )
            stress[:, 0, 1] = grid.cell_centers[:, 1] ** 2
            return reynolds_divergence(
                _quadratic_velocity(grid), stress, schemes
            ).source

        assert_matches_cuda(run, make_grid())
