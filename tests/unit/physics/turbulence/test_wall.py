"""Wall-function cells: pinning, boundary correction and generation."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest
import torch
from torch import Tensor

from gridfoam.boundary.conditions.wall import (
    EpsilonWallFunctionBC,
    wall_cell_values,
)
from gridfoam.core.fields import CellField
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.field_names import FieldName
from gridfoam.physics.turbulence._wall import (
    WallCellBoundary,
    correct_wall_cells,
    pin_wall_cells,
    wall_generation,
)
from gridfoam.utils.dimensions import (
    dimTurbulentDissipationRate,
    dimTurbulentKineticEnergy,
    dimViscosity,
)

if TYPE_CHECKING:
    from tests.unit.physics.turbulence.conftest import ShearFlow

DTYPE = torch.float64


def _eps_wall(flow: ShearFlow, value: float = 1.0) -> CellField:
    """Dissipation with an ``epsilonWallFunction`` on the lower wall."""
    field = flow.scalar(
        "epsilon",
        value,
        dimTurbulentDissipationRate,
        {Patch.Y_MINUS: EpsilonWallFunctionBC()},
        corrected=False,
    )
    return correct_wall_cells(
        field,
        phi=flow.phi(),
        nu=flow.nu(),
        k=flow.scalar("k", 1.0, dimTurbulentKineticEnergy),
    )


def _wall_cells(flow: ShearFlow) -> Tensor:
    """Cells that touch the lower wall."""
    return flow.grid.cell_centers[:, 1] < 0.2


def _bare_epsilon(flow: ShearFlow) -> CellField:
    """Dissipation without any boundary conditions."""
    return CellField.zeros(
        flow.grid, dimTurbulentDissipationRate, name=FieldName("epsilon")
    )


def _zero_gradient_epsilon(flow: ShearFlow) -> CellField:
    """Dissipation with zero gradient on every wall."""
    return flow.scalar("epsilon", 1.0, dimTurbulentDissipationRate)


class TestNumerics:
    def test_without_walls_nothing_is_pinned(self, flow: ShearFlow) -> None:
        epsilon = flow.scalar("epsilon", 1.0, dimTurbulentDissipationRate)
        k = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
        out, fixed = pin_wall_cells(
            epsilon, WallCellBoundary(flow.phi(), flow.nu(), k)
        )
        assert fixed is None
        torch.testing.assert_close(out.data, epsilon.data)

    def test_wall_cells_are_pinned_to_the_wall_function(
        self, flow: ShearFlow
    ) -> None:
        epsilon = _eps_wall(flow, 1.0)
        k = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
        nu = flow.nu()
        out, fixed = pin_wall_cells(
            epsilon, WallCellBoundary(flow.phi(), nu, k)
        )
        wall = wall_cell_values(epsilon, nu=nu, k=k)
        assert fixed is not None
        assert wall is not None
        cells, values = fixed
        assert set(cells.tolist()) == set(
            torch.nonzero(_wall_cells(flow)).flatten().tolist()
        )
        torch.testing.assert_close(values, wall[0][cells])
        torch.testing.assert_close(out.data[cells], values)
        other = ~_wall_cells(flow)
        torch.testing.assert_close(out.data[other], epsilon.data[other])
        assert torch.all(values > 0.0)

    def test_dissipation_boundary_equals_the_adjacent_wall_cell(
        self, flow: ShearFlow
    ) -> None:
        epsilon = _eps_wall(flow, 1.0)
        k = flow.scalar("k", 2.0, dimTurbulentKineticEnergy)
        corrected = correct_wall_cells(
            epsilon, phi=flow.phi(), nu=flow.nu(), k=k
        )
        assert corrected.boundary is not None
        assert corrected.boundary.values is not None
        block = flow.grid.patches[Patch.Y_MINUS][0]
        face = corrected.boundary.values.psi.on_patch(block)
        wall = wall_cell_values(epsilon, nu=flow.nu(), k=k)
        assert wall is not None
        torch.testing.assert_close(face, wall[0][block.adj_cells])

    def test_dissipation_without_a_wall_function_keeps_the_cell_values(
        self, flow: ShearFlow
    ) -> None:
        epsilon = flow.scalar("epsilon", 1.5, dimTurbulentDissipationRate)
        corrected = correct_wall_cells(
            epsilon,
            phi=flow.phi(),
            nu=flow.nu(),
            k=flow.scalar("k", 1.0, dimTurbulentKineticEnergy),
        )
        torch.testing.assert_close(corrected.data, epsilon.data)

    @pytest.mark.parametrize(
        "epsilon",
        [_bare_epsilon, _zero_gradient_epsilon],
        ids=["no-boundary-conditions", "no-wall-function"],
    )
    def test_wall_generation_without_a_wall_function_is_unchanged(
        self, flow: ShearFlow, epsilon: Callable[[ShearFlow], CellField]
    ) -> None:
        generation = torch.full((flow.grid.num_cells,), 5.0, dtype=DTYPE)
        out = wall_generation(
            generation,
            flow.velocity(),
            flow.nu(),
            flow.scalar("nut", 0.01, dimViscosity),
            flow.scalar("k", 1.0, dimTurbulentKineticEnergy),
            epsilon(flow),
        )
        torch.testing.assert_close(out, generation)

    def test_wall_generation_replaces_only_the_wall_cells(
        self, flow: ShearFlow
    ) -> None:
        generation = torch.full((flow.grid.num_cells,), 5.0, dtype=DTYPE)
        out = wall_generation(
            generation,
            flow.velocity(2.0),
            flow.nu(),
            flow.scalar("nut", 0.01, dimViscosity),
            flow.scalar("k", 1.0, dimTurbulentKineticEnergy),
            _eps_wall(flow),
        )
        wall = _wall_cells(flow)
        torch.testing.assert_close(out[~wall], generation[~wall])
        assert torch.all(out[wall] > 0.0)
        assert torch.all(out[wall] != generation[wall])

    def test_wall_generation_grows_with_the_wall_slip(
        self, flow: ShearFlow
    ) -> None:
        generation = torch.zeros(flow.grid.num_cells, dtype=DTYPE)

        def at(rate: float) -> Tensor:
            return wall_generation(
                generation,
                flow.velocity(rate),
                flow.nu(),
                flow.scalar("nut", 0.01, dimViscosity),
                flow.scalar("k", 1.0, dimTurbulentKineticEnergy),
                _eps_wall(flow),
            )

        wall = _wall_cells(flow)
        assert torch.all(at(4.0)[wall] > at(1.0)[wall])
        torch.testing.assert_close(
            at(0.0)[wall], torch.zeros_like(at(0.0)[wall])
        )
