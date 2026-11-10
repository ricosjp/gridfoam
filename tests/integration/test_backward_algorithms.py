"""Time history is stored once per step and read by ``ddt``."""

from __future__ import annotations

from pathlib import Path

import torch
from tests.helpers import make_grid
from tests.integration.algorithms.test_pressure_coupling import flow_case

from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.fv.operators.ddt import ddt, old_time_levels
from gridfoam.meta.enums import DdtScheme
from gridfoam.meta.field_names import VELOCITY
from gridfoam.runner import Runner
from gridfoam.utils.dimensions import dimless


def test_store_old_time_is_what_euler_ddt_reads() -> None:
    """Euler ``ddt`` uses the values archived by ``store_old_time``.

    ``backward`` keeps two levels. One Euler archive does not.
    """
    grid = make_grid((4, 4, 1))
    field = CellField.uniform(grid, 3.0, dimless, name=VELOCITY)
    stored = field.store_old_time(0.2, levels=old_time_levels(DdtScheme.EULER))
    assert old_time_levels(DdtScheme.EULER) == 1
    assert old_time_levels(DdtScheme.BACKWARD) == 2
    assert old_time_levels(DdtScheme.STEADY_STATE) == 0
    assert stored.old_time is not None
    assert stored.old_time.old_time is None
    assert stored.delta_t0 == 0.2

    matrix = ddt(stored, 0.1, DdtScheme.EULER)
    torch.testing.assert_close(matrix.diag, grid.cell_volumes / 0.1)
    torch.testing.assert_close(
        matrix.source, grid.cell_volumes * (stored.old_time.data / 0.1)
    )

    nested = stored.store_old_time(
        0.2, levels=old_time_levels(DdtScheme.BACKWARD)
    )
    assert nested.old_time is not None
    assert nested.old_time.old_time is not None


def test_one_piso_step_archives_the_start_field_once(tmp_path: Path) -> None:
    """One PISO step stores the pre-step velocity and no older level.

    The internal velocity is perturbed before the step. Euler keeps a
    single ``old_time``, so a second archive during the pressure
    correctors would replace that snapshot with the updated velocity.
    """
    config = flow_case(
        tmp_path,
        algorithm="PISO",
        end_time=0.1,
        delta_t=0.1,
        n_correctors=2,
    )
    runner = Runner.from_config(config)
    case = runner.prepare()
    velocity = case.fields[VELOCITY]
    data = velocity.data.clone()
    data[:, 0] = torch.linspace(
        0.2, 1.5, data.shape[0], dtype=data.dtype, device=data.device
    )
    case.fields[VELOCITY] = correct_boundary(velocity.with_data(data))
    initial = case.fields[VELOCITY].data.clone()

    state = runner.run(case)
    old = state.velocity.old_time
    assert old is not None
    assert old.old_time is None
    assert state.velocity.delta_t0 == 0.1
    torch.testing.assert_close(old.data, initial)
    assert not torch.allclose(state.velocity.data, initial)
