"""Velocity gradient, divergence and strain production of the closures."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda

from gridfoam.boundary.conditions.basic import DirichletBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.operators.flux import flux
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.field_names import FieldName
from gridfoam.physics.turbulence._kinematics import (
    strain_production,
    velocity_divergence,
    velocity_gradient,
)
from gridfoam.utils.dimensions import dimVelocity

if TYPE_CHECKING:
    from tests.unit.physics.turbulence.conftest import ShearFlow

DTYPE = torch.float64


class TestNumerics:
    @pytest.mark.parametrize("rate", [0.5, 3.0])
    def test_strain_production_of_simple_shear_is_the_rate_squared(
        self, rate: float
    ) -> None:
        gradient = torch.zeros(4, 3, 3, dtype=DTYPE)
        gradient[:, 0, 1] = rate
        torch.testing.assert_close(
            strain_production(gradient),
            torch.full((4,), rate**2, dtype=DTYPE),
        )

    def test_strain_production_of_an_axisymmetric_stretch(self) -> None:
        # dev(2 symm) = diag(-2, 0, 2) for diag(1, 2, 3): 1(-2) + 3(2) = 4.
        gradient = torch.zeros(1, 3, 3, dtype=DTYPE)
        gradient[0] = torch.diag(torch.tensor([1.0, 2.0, 3.0], dtype=DTYPE))
        torch.testing.assert_close(
            strain_production(gradient), torch.tensor([4.0], dtype=DTYPE)
        )

    @pytest.mark.gpu
    def test_strain_production_matches_cuda(self) -> None:
        generator = torch.Generator().manual_seed(2)
        gradient = torch.randn(5, 3, 3, generator=generator, dtype=DTYPE)
        assert_matches_cuda(strain_production, gradient)

    def test_velocity_gradient_of_simple_shear(
        self, flow: ShearFlow, schemes: FvDiscretization
    ) -> None:
        gradient = velocity_gradient(flow.velocity(2.0), flow.phi(), schemes)
        expected = torch.zeros(flow.grid.num_cells, 3, 3, dtype=DTYPE)
        expected[:, 0, 1] = 2.0
        torch.testing.assert_close(gradient, expected)

    def test_velocity_divergence_of_a_uniform_stretch_is_one(
        self, fine_flow: ShearFlow
    ) -> None:
        # U = (x, 0, 0) with exact wall values: div(phi) = 1 per volume.
        grid = fine_flow.grid
        data = torch.zeros(grid.num_cells, 3, dtype=DTYPE)
        data[:, 0] = grid.cell_centers[:, 0]
        velocity = CellField(
            grid, data, dimVelocity, name=FieldName("U")
        ).with_boundary_conditions(
            fine_flow.conditions(
                {
                    Patch.X_MINUS: DirichletBC(torch.zeros(3, dtype=DTYPE)),
                    Patch.X_PLUS: DirichletBC(
                        torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE)
                    ),
                }
            )
        )
        divergence = velocity_divergence(flux(correct_boundary(velocity)))
        torch.testing.assert_close(
            divergence, torch.ones(grid.num_cells, dtype=DTYPE)
        )

    def test_velocity_divergence_of_a_zero_flux_is_zero(
        self, flow: ShearFlow
    ) -> None:
        torch.testing.assert_close(
            velocity_divergence(flow.phi(0.0)),
            torch.zeros(flow.grid.num_cells, dtype=DTYPE),
        )
