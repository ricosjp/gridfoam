"""Force directions and uniform pressure on a closed box."""

from __future__ import annotations

import pytest
import torch

from gridfoam.boundary.conditions.basic import ZeroGradientBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.interface import IGrid
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.meta.config import DragLiftCoord, DragPitchCoord, ForceCoeffConfig
from gridfoam.meta.config.fvschemes import FvSchemesConfig
from gridfoam.meta.enums import ForceCoordMode
from gridfoam.meta.field_names import NU_EFF, PRESSURE, VELOCITY
from gridfoam.post.forces import ForceEvaluator
from gridfoam.post.forces.coord import OrthonormalCoord
from gridfoam.utils.dimensions import (
    dimKinematicPressure,
    dimVelocity,
    dimViscosity,
)


def test_drag_lift_directions_are_right_handed() -> None:
    """Non-orthogonal drag and lift become a right-handed basis.

    Drag is ``+x``. Lift, after removing its drag component, is ``+z``.
    The side axis is their cross product.
    """
    coord = OrthonormalCoord.from_local_coord(
        DragLiftCoord(
            mode=ForceCoordMode.DRAG_LIFT,
            drag_dir=(2.0, 0.0, 0.0),
            lift_dir=(1.0, 0.0, 3.0),
            center_of_rotation=(0.0, 0.0, 0.0),
        )
    )
    _assert_right_handed(coord)
    assert torch.allclose(
        coord.e1, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    )
    assert torch.allclose(
        coord.e3, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    )


def test_drag_pitch_directions_are_right_handed() -> None:
    """Non-orthogonal drag and pitch become a right-handed basis.

    The pitch axis, after removing its drag component, is ``+y``.
    """
    coord = OrthonormalCoord.from_local_coord(
        DragPitchCoord(
            mode=ForceCoordMode.DRAG_PITCH,
            drag_dir=(1.0, 0.0, 0.0),
            pitch_axis=(0.5, 1.0, 0.0),
            center_of_rotation=(0.0, 0.0, 0.0),
        )
    )
    _assert_right_handed(coord)
    assert torch.allclose(
        coord.e2, torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    )


def _assert_right_handed(coord: OrthonormalCoord) -> None:
    """Check that ``coord`` is orthonormal and right-handed.

    Parameters
    ----------
    coord : OrthonormalCoord
        Drag, side and lift axes.
    """
    for axis in (coord.e1, coord.e2, coord.e3):
        length = torch.linalg.vector_norm(axis).item()
        assert length == pytest.approx(1.0, abs=1.0e-12)
    assert abs(torch.dot(coord.e1, coord.e2).item()) < 1.0e-12
    assert abs(torch.dot(coord.e2, coord.e3).item()) < 1.0e-12
    assert abs(torch.dot(coord.e3, coord.e1).item()) < 1.0e-12
    assert torch.allclose(torch.linalg.cross(coord.e1, coord.e2), coord.e3)


def test_uniform_pressure_on_a_closed_box_integrates_to_zero(
    closed_box_grid: IGrid,
) -> None:
    """Uniform pressure and a resting fluid produce no load on a closed box.

    Every domain face is included. The coefficient scale is one half, so a
    missed face would leave an O(1) coefficient.
    """
    grid = closed_box_grid
    boundaries = {name: ZeroGradientBC() for name in grid.patches}
    pressure = correct_boundary(
        CellField.uniform(
            grid,
            2.5,
            dimKinematicPressure,
            name=PRESSURE,
            boundary_conditions=boundaries,
        )
    )
    velocity = correct_boundary(
        CellField.zeros(
            grid,
            dimVelocity,
            (3,),
            name=VELOCITY,
            boundary_conditions=boundaries,
        )
    )
    viscosity = CellField.uniform(grid, 0.01, dimViscosity, name=NU_EFF)
    scheme = FvDiscretization(
        FvSchemesConfig.model_validate(
            {"gradSchemes": {"default": "Gauss linear"}}
        )
    )
    evaluator = ForceEvaluator(
        grid,
        ForceCoeffConfig.model_validate(
            {
                "local_coord": {
                    "drag_dir": [1.0, 0.0, 0.0],
                    "lift_dir": [0.0, 0.0, 1.0],
                    "center_of_rotation": [0.5, 0.5, 0.5],
                },
                "patches": [str(name) for name in grid.patches],
                "rho": 1.0,
                "magUInf": 1.0,
                "Aref": 1.0,
                "lRef": 1.0,
            }
        ),
        scheme,
    )
    coefficients = evaluator.evaluate(
        pressure, velocity, viscosity, time=0.0
    ).coefficients
    for name in ("Cd", "Cs", "Cl", "CmRoll", "CmPitch", "CmYaw"):
        assert abs(float(getattr(coefficients, name))) < 1.0e-8
