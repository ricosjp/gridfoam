"""Implicit time derivative on a stationary grid.

``Euler`` puts ``V / deltaT`` on the diagonal and ``V psi_old / deltaT``
in the source. ``steadyState`` is a zero matrix. ``backward`` uses the
same diagonal as Euler until a second old level exists; with two stored
steps it uses the variable-step BDF2 weight.
"""

from __future__ import annotations

import torch
from tests.helpers import make_grid

from gridfoam.core.fields.cell import CellField
from gridfoam.fv import ddt
from gridfoam.meta.enums import DdtScheme
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless


def test_euler_puts_volume_over_delta_t_on_the_diagonal() -> None:
    """Euler residual is ``V (psi - psi_old) / deltaT``."""
    grid = make_grid((4, 4, 1))
    dt = 0.1
    field = CellField.uniform(
        grid, 2.0, dimless, name=field_name("q")
    ).store_old_time(dt)
    field = field.with_data(torch.full_like(field.data, 3.0))

    matrix = ddt(field, dt, DdtScheme.EULER)

    torch.testing.assert_close(
        matrix.diag, grid.cell_volumes / dt, atol=1e-12, rtol=1e-12
    )
    action = matrix.multiply(field.data) - matrix.source
    expected = grid.cell_volumes * (field.data - field.old_time.data) / dt
    torch.testing.assert_close(action, expected, atol=1e-12, rtol=1e-12)
    assert matrix.component_shape == ()


def test_steady_state_ddt_is_a_zero_matrix() -> None:
    """``steadyState`` drops the time term."""
    grid = make_grid((2, 2, 1))
    field = CellField.uniform(grid, 1.0, dimless, name=field_name("q"))

    matrix = ddt(field, 0.2, DdtScheme.STEADY_STATE)

    torch.testing.assert_close(matrix.diag, torch.zeros_like(matrix.diag))
    torch.testing.assert_close(matrix.source, torch.zeros_like(matrix.source))


def test_backward_uses_euler_until_a_second_level_exists() -> None:
    """One stored level keeps the Euler diagonal ``V / deltaT``."""
    grid = make_grid((2, 2, 1))
    dt = 0.1
    field = CellField.uniform(
        grid, 1.0, dimless, name=field_name("q")
    ).store_old_time(dt)
    assert field.old_time is not None
    assert field.old_time.old_time is None

    matrix = ddt(field, dt, DdtScheme.BACKWARD)

    torch.testing.assert_close(
        matrix.diag, grid.cell_volumes / dt, atol=1e-12, rtol=1e-12
    )


def test_backward_variable_step_diagonal() -> None:
    """Two stored steps use ``a = 1 + dt / (dt + dt0)``.

    ``dt = 0.3`` and ``dt0 = 0.2`` give ``a = 1.6``, so the diagonal is
    ``1.6 V / dt``.
    """
    grid = make_grid((2, 2, 1))
    field = CellField.uniform(grid, 0.0, dimless, name=field_name("q"))
    field = field.store_old_time(0.2)
    field = field.with_data(torch.full_like(field.data, 0.04))
    field = field.store_old_time(0.2, levels=2)
    field = field.with_data(torch.full_like(field.data, 0.25))
    assert field.old_time is not None and field.old_time.old_time is not None

    matrix = ddt(field, 0.3, DdtScheme.BACKWARD)

    torch.testing.assert_close(
        matrix.diag, grid.cell_volumes * 1.6 / 0.3, atol=1e-12, rtol=1e-12
    )
