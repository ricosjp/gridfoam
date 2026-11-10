"""A Newtonian model returns the configured kinematic viscosity."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.grids import make_grid

from gridfoam.core.fields import CellField
from gridfoam.meta.config.property import NewtonianCoeffs
from gridfoam.meta.field_names import NU, VELOCITY
from gridfoam.physics.flow.viscosity import kinematic_viscosity
from gridfoam.utils.dimensions import dimVelocity, dimViscosity


def test_newtonian_returns_the_configured_scalar_viscosity() -> None:
    """``nu`` is one value per cell, on the velocity's device and dtype."""
    grid = make_grid()
    velocity = CellField.zeros(grid, dimVelocity, (3,), name=VELOCITY)
    nu = kinematic_viscosity(NewtonianCoeffs(nu=0.1), velocity)
    assert nu.name == NU
    assert nu.dimension == dimViscosity
    assert nu.component_shape == ()
    assert nu.data.shape == (grid.num_cells,)
    assert nu.data.dtype == grid.dtype
    assert nu.data.device == grid.device
    torch.testing.assert_close(nu.data, torch.full_like(nu.data, 0.1))


def test_newtonian_values_reach_a_downstream_autograd() -> None:
    """A downstream scale sees the sum of the configured viscosity."""
    grid = make_grid()
    velocity = CellField.zeros(grid, dimVelocity, (3,), name=VELOCITY)
    nu = kinematic_viscosity(NewtonianCoeffs(nu=0.1), velocity)
    scale = torch.ones(
        (),
        dtype=grid.dtype,
        device=grid.device,
        requires_grad=True,
    )
    (nu.data * scale).sum().backward()
    assert scale.grad is not None
    torch.testing.assert_close(
        scale.grad,
        torch.full_like(scale, 0.1 * grid.num_cells),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_newtonian_viscosity_uses_the_velocity_device() -> None:
    """The viscosity tensor is created on the velocity grid's device."""
    grid = make_grid(device=torch.device("cuda"))
    velocity = CellField.zeros(grid, dimVelocity, (3,), name=VELOCITY)
    nu = kinematic_viscosity(NewtonianCoeffs(nu=0.02), velocity)
    assert nu.data.device == grid.device
    assert nu.data.device.type == "cuda"
    torch.testing.assert_close(nu.data, torch.full_like(nu.data, 0.02))
