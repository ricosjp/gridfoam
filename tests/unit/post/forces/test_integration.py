"""Pressure and viscous traction on domain and immersed patches."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import immersed_plane_grid, make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid._patch_faces import PatchFaces
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.meta.config.fvschemes import FvSchemesConfig
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import BoundaryKind
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.field_names import NU_EFF, PRESSURE, VELOCITY
from gridfoam.post.forces.integration import SurfaceForces, integrate_forces
from gridfoam.utils.dimensions import (
    dimKinematicPressure,
    dimVelocity,
    dimViscosity,
)

RHO = 2.0
NU = 0.1
SHEAR = 0.5
SCHEME = FvDiscretization(
    FvSchemesConfig.model_validate({"gradSchemes": {"default": "Gauss linear"}})
)


def _is_empty(grid: IGrid, name: PatchName) -> bool:
    return all(block.Sf.abs().sum() == 0 for block in grid.patches[name])


def _pressure(grid: IGrid, values: Tensor) -> CellField:
    """Cell pressure whose boundary faces copy the adjacent cell."""
    conditions = {
        name: EmptyBC() if _is_empty(grid, name) else ZeroGradientBC()
        for name in grid.patches
    }
    field = CellField(grid, values, dimKinematicPressure, name=PRESSURE)
    return correct_boundary(field.with_boundary_conditions(conditions))


def _zero_pressure(grid: IGrid) -> CellField:
    return _pressure(grid, torch.zeros_like(grid.cell_centers[:, 0]))


def _ramp_pressure(grid: IGrid, slope: float = 1.0) -> CellField:
    return _pressure(grid, slope * grid.cell_centers[:, 0])


def _rest(grid: IGrid) -> CellField:
    conditions = {
        name: EmptyBC() if _is_empty(grid, name) else ZeroGradientBC()
        for name in grid.patches
    }
    field = CellField.zeros(
        grid, dimVelocity, (3,), name=VELOCITY, boundary_conditions=conditions
    )
    return correct_boundary(field)


def _shear(grid: IGrid, rate: float = SHEAR) -> CellField:
    """``U = (rate * y, 0, 0)`` with exact wall values on the y patches."""
    conditions: dict[PatchName, EmptyBC | ZeroGradientBC | DirichletBC] = {}
    for name in grid.patches:
        if _is_empty(grid, name):
            conditions[name] = EmptyBC()
        elif name in (Patch.Y_MINUS, Patch.Y_PLUS):
            wall = 0.0 if name == Patch.Y_MINUS else 1.0
            value = torch.tensor(
                [rate * wall, 0.0, 0.0],
                dtype=grid.dtype,
                device=grid.device,
            )
            conditions[name] = DirichletBC(value)
        else:
            conditions[name] = ZeroGradientBC()
    data = torch.zeros(grid.num_cells, 3, dtype=grid.dtype, device=grid.device)
    data[:, 0] = rate * grid.cell_centers[:, 1]
    field = CellField(grid, data, dimVelocity, name=VELOCITY)
    return correct_boundary(field.with_boundary_conditions(conditions))


def _integrate(
    grid: IGrid,
    names: Sequence[PatchName],
    pressure: CellField,
    velocity: CellField,
    *,
    rho: float = RHO,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    surface_integration: bool = True,
    sides: Sequence[PatchFaces] | None = None,
) -> SurfaceForces:
    viscosity = CellField.uniform(grid, NU, dimViscosity, name=NU_EFF)
    return integrate_forces(
        sides
        if sides is not None
        else [side for name in names for side in grid.patches[name]],
        pressure,
        velocity,
        viscosity,
        SCHEME.fvc.grad(velocity),
        rho=rho,
        center=torch.tensor(center, dtype=grid.dtype, device=grid.device),
        surface_integration=surface_integration,
    )


def _vector(*values: float) -> Tensor:
    return torch.tensor(values, dtype=torch.float64)


def _immersed_sides(grid: IGrid) -> list[PatchFaces]:
    return [
        side
        for blocks in grid.patches.values()
        for side in blocks
        if side.kind is BoundaryKind.IMMERSED
    ]


@pytest.fixture
def box() -> AxisProjectedGrid:
    return make_grid()


class TestErrorHandling:
    """Immersed faces need usable triangle normals."""

    @pytest.mark.parametrize("bad", [0.0, float("nan")], ids=["zero", "nan"])
    def test_invalid_immersed_normal(self, tmp_path: Path, bad: float) -> None:
        grid = immersed_plane_grid(tmp_path, 4, 0.3)
        side = _immersed_sides(grid)[0]
        broken = dataclasses.replace(
            side, wall_normal=torch.full_like(side.wall_normal, bad)
        )
        with pytest.raises(ValueError, match="invalid triangle normals"):
            _integrate(
                grid,
                [],
                _ramp_pressure(grid),
                _rest(grid),
                sides=[broken],
            )


class TestNumerics:
    """Traction integrals match closed-form sums on a small box."""

    def test_pressure_ramp_pushes_along_gradient(
        self, box: AxisProjectedGrid
    ) -> None:
        loads = _integrate(
            box, list(box.patches), _ramp_pressure(box), _rest(box)
        )
        # rho * (p_outlet - p_inlet) * outlet area = 2 * 0.75 * 0.1
        torch.testing.assert_close(
            loads.pressure_force, _vector(0.15, 0.0, 0.0)
        )
        torch.testing.assert_close(loads.viscous_force, torch.zeros(3).double())

    def test_force_is_sum_of_pressure_and_viscous_parts(
        self, box: AxisProjectedGrid
    ) -> None:
        loads = _integrate(
            box, [Patch.Y_PLUS], _ramp_pressure(box), _shear(box)
        )
        torch.testing.assert_close(
            loads.force, loads.pressure_force + loads.viscous_force
        )
        torch.testing.assert_close(
            loads.moment, loads.pressure_moment + loads.viscous_moment
        )

    def test_uniform_pressure_on_closed_box_has_no_net_load(
        self, box: AxisProjectedGrid
    ) -> None:
        pressure = _pressure(box, torch.full((box.num_cells,), 3.0).double())
        loads = _integrate(
            box,
            list(box.patches),
            pressure,
            _rest(box),
            center=(0.5, 0.5, 0.05),
        )
        torch.testing.assert_close(
            loads.force, torch.zeros(3, dtype=torch.float64), atol=1e-14, rtol=0
        )
        torch.testing.assert_close(
            loads.moment,
            torch.zeros(3, dtype=torch.float64),
            atol=1e-14,
            rtol=0,
        )

    @pytest.mark.parametrize("rho", [0.5, 1.0, 4.0])
    def test_loads_scale_with_density(
        self, box: AxisProjectedGrid, rho: float
    ) -> None:
        loads = _integrate(
            box,
            [Patch.Y_PLUS],
            _ramp_pressure(box),
            _shear(box),
            rho=rho,
        )
        # Pressure sum over the top faces: 0.1 * rho; wall shear: rho*nu*g*A.
        torch.testing.assert_close(
            loads.pressure_force, _vector(0.0, 0.05 * rho, 0.0)
        )
        torch.testing.assert_close(
            loads.viscous_force, _vector(-rho * NU * SHEAR * 0.1, 0.0, 0.0)
        )

    @pytest.mark.parametrize(
        ("patch", "sign"),
        [(Patch.Y_PLUS, -1.0), (Patch.Y_MINUS, 1.0)],
        ids=["top", "bottom"],
    )
    def test_wall_shear_opposes_the_stream_on_each_wall(
        self, box: AxisProjectedGrid, patch: Patch, sign: float
    ) -> None:
        loads = _integrate(
            box,
            [patch],
            _zero_pressure(box),
            _shear(box),
        )
        expected = sign * RHO * NU * SHEAR * 0.1
        torch.testing.assert_close(
            loads.viscous_force, _vector(expected, 0.0, 0.0)
        )

    def test_opposite_walls_cancel_for_uniform_shear(
        self, box: AxisProjectedGrid
    ) -> None:
        pressure = _zero_pressure(box)
        loads = _integrate(
            box, [Patch.Y_MINUS, Patch.Y_PLUS], pressure, _shear(box)
        )
        torch.testing.assert_close(
            loads.viscous_force,
            torch.zeros(3, dtype=torch.float64),
            atol=1e-14,
            rtol=0,
        )

    def test_empty_patches_carry_no_load(self, box: AxisProjectedGrid) -> None:
        loads = _integrate(
            box,
            [Patch.Z_MINUS, Patch.Z_PLUS],
            _ramp_pressure(box),
            _shear(box),
        )
        for value in (
            loads.pressure_force,
            loads.viscous_force,
            loads.pressure_moment,
            loads.viscous_moment,
        ):
            assert float(value.abs().sum()) == 0.0

    def test_no_patches_give_zero_loads(self, box: AxisProjectedGrid) -> None:
        loads = _integrate(box, [], _ramp_pressure(box), _shear(box))
        assert float(loads.force.abs().sum()) == 0.0
        assert float(loads.moment.abs().sum()) == 0.0

    def test_moment_shifts_by_lever_times_force(
        self, box: AxisProjectedGrid
    ) -> None:
        names = list(box.patches)
        pressure, velocity = _ramp_pressure(box), _rest(box)
        origin = _integrate(box, names, pressure, velocity)
        centred = _integrate(
            box, names, pressure, velocity, center=(0.5, 0.5, 0.05)
        )
        torch.testing.assert_close(
            centred.moment,
            torch.zeros(3, dtype=torch.float64),
            atol=1e-14,
            rtol=0,
        )
        torch.testing.assert_close(
            origin.moment,
            torch.linalg.cross(_vector(0.5, 0.5, 0.05), origin.force),
        )

    def test_viscous_stress_uses_deviatoric_strain(
        self, box: AxisProjectedGrid
    ) -> None:
        loads = _integrate(
            box,
            [Patch.Y_PLUS],
            _zero_pressure(box),
            _shear(box),
        )
        assert float(loads.viscous_force[1]) == pytest.approx(0.0, abs=1e-14)
        assert float(loads.viscous_force[2]) == pytest.approx(0.0, abs=1e-14)

    @pytest.mark.parametrize("surface_integration", [True, False])
    def test_immersed_sheet_sees_the_pressure_jump(
        self, tmp_path: Path, surface_integration: bool
    ) -> None:
        grid = immersed_plane_grid(tmp_path, 4, 0.3)
        sides = _immersed_sides(grid)
        loads = _integrate(
            grid,
            [],
            _ramp_pressure(grid),
            _rest(grid),
            sides=sides,
            surface_integration=surface_integration,
        )
        # Owner side (cell 1, p=0.375) and neighbour side (cell 2, p=0.625)
        # push on opposite sides of a 0.1 x 0.1 sheet.
        torch.testing.assert_close(
            loads.pressure_force,
            _vector(RHO * (0.375 - 0.625) * 0.01, 0.0, 0.0),
        )

    def test_uniform_pressure_cancels_across_an_immersed_sheet(
        self, tmp_path: Path
    ) -> None:
        grid = immersed_plane_grid(tmp_path, 4, 0.3)
        pressure = _pressure(grid, torch.full((grid.num_cells,), 5.0).double())
        loads = _integrate(
            grid, [], pressure, _rest(grid), sides=_immersed_sides(grid)
        )
        torch.testing.assert_close(
            loads.pressure_force,
            torch.zeros(3, dtype=torch.float64),
            atol=1e-14,
            rtol=0,
        )

    def test_snapped_cell_still_carries_wall_shear(
        self, tmp_path: Path
    ) -> None:
        """A cell snapped onto the wall must not report zero wall shear.

        The plane sits 0.05 cells past the owner-side centre, so that cell
        is snapped and holds the wall value.  ``U_y = s (x - x_w)`` gives
        the shear ``rho nu s`` on both sides of the sheet.
        """
        grid = immersed_plane_grid(tmp_path, 4, 0.05)
        sides = _immersed_sides(grid)
        snapped = [side for side in sides if bool(side.near_boundary.any())]
        regular = [side for side in sides if not bool(side.near_boundary.any())]
        assert len(snapped) == 1 and len(regular) == 1
        wall = float(
            (
                grid.cell_centers[snapped[0].adj_cells, 0]
                + snapped[0].d_vec[:, 0]
            )[0]
        )
        data = torch.zeros(grid.num_cells, 3, dtype=grid.dtype)
        data[:, 1] = SHEAR * (grid.cell_centers[:, 0] - wall)
        data[snapped[0].adj_cells, 1] = (
            0.0  # the snapped cell holds the wall value
        )
        conditions: dict[PatchName, DirichletBC | ZeroGradientBC] = {
            name: ZeroGradientBC() for name in grid.patches
        }
        conditions["_default"] = DirichletBC(torch.zeros(3, dtype=grid.dtype))
        velocity = correct_boundary(
            CellField(
                grid, data, dimVelocity, name=VELOCITY
            ).with_boundary_conditions(conditions)
        )
        pressure = _zero_pressure(grid)
        expected = RHO * NU * SHEAR * 0.01
        for side in (*snapped, *regular):
            loads = _integrate(grid, [], pressure, velocity, sides=[side])
            torch.testing.assert_close(
                loads.viscous_force[1].abs(),
                torch.tensor(expected, dtype=grid.dtype),
                rtol=0.1,
                atol=0.0,
            )

    def test_gradient_reaches_pressure(self, box: AxisProjectedGrid) -> None:
        values = box.cell_centers[:, 0].clone().requires_grad_()
        pressure = _pressure(box, values)
        loads = _integrate(box, list(box.patches), pressure, _rest(box))
        loads.pressure_force[0].backward()
        assert values.grad is not None
        assert float(values.grad.abs().sum()) > 0.0

    @pytest.mark.gpu
    def test_matches_cuda(self) -> None:
        def run(grid: IGrid) -> Tensor:
            loads = _integrate(
                grid, [Patch.Y_PLUS], _ramp_pressure(grid), _shear(grid)
            )
            return torch.cat([loads.force, loads.moment])

        assert_matches_cuda(run, make_grid())
