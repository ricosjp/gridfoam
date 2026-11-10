"""Nearest-cell transfer preserves a linear field on an identical mesh.

Two grids built at the same resolution are the same cell set. Mapping a
linear cell field onto the second grid recovers that line at the new
centres. The source field is left unchanged.
"""

from __future__ import annotations

import torch
from tests.helpers import make_grid

from gridfoam.core.fields import CellField
from gridfoam.core.fields.transfer import transfer_cell_fields
from gridfoam.meta.field_names import PRESSURE, VELOCITY
from gridfoam.utils.dimensions import dimKinematicPressure, dimVelocity


def test_identity_transfer_preserves_a_linear_cell_field() -> None:
    """Velocity and pressure stay on the line ``x`` and ``y`` after transfer."""
    source = make_grid((4, 4, 1))
    target = make_grid((4, 4, 1))
    centres = source.cell_centers
    zeros = torch.zeros(
        source.num_cells, dtype=source.dtype, device=source.device
    )
    velocity_data = torch.stack((centres[:, 0], zeros, zeros), dim=1)
    pressure_data = centres[:, 1].clone()
    velocity = CellField(source, velocity_data, dimVelocity, name=VELOCITY)
    pressure = CellField(
        source, pressure_data, dimKinematicPressure, name=PRESSURE
    )

    mapped = transfer_cell_fields(
        {VELOCITY: velocity, PRESSURE: pressure},
        target,
    )

    target_centres = target.cell_centers
    assert torch.allclose(mapped[VELOCITY].data[:, 0], target_centres[:, 0])
    transverse = mapped[VELOCITY].data[:, 1:]
    assert torch.allclose(transverse, torch.zeros_like(transverse))
    assert torch.allclose(mapped[PRESSURE].data, target_centres[:, 1])
    assert torch.equal(velocity.data, velocity_data)
    assert torch.equal(pressure.data, pressure_data)
