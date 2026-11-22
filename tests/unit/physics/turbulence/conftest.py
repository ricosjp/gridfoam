"""Small shear-flow cases shared by the turbulence tests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pytest
import torch
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.meta.field_names import EPSILON, NU_TILDA, OMEGA, FieldName, K

# ``gridfoam.algorithm`` must load first: the turbulence modules and the
# algorithm package import each other, so entering through a transport
# module fails with a circular import.
import gridfoam.algorithm  # noqa: F401  # isort: skip
from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.utils.dimensions import (
    PhlowerDimensionTensor,
    dimSpecificDissipationRate,
    dimTurbulentDissipationRate,
    dimTurbulentKineticEnergy,
    dimVelocity,
    dimViscosity,
    dimVolumetricFlux,
)

DTYPE = torch.float64
NU = 1e-3


def zero_gradient_conditions(
    grid: AxisProjectedGrid,
    special: dict[PatchName, BoundaryCondition] | None = None,
) -> dict[PatchName, BoundaryCondition]:
    """Zero gradient everywhere, empty on z, with ``special`` overrides."""
    overrides = {} if special is None else special
    return {
        name: (
            EmptyBC()
            if name in (Patch.Z_MINUS, Patch.Z_PLUS)
            else overrides.get(name, ZeroGradientBC())
        )
        for name in grid.patches
    }


@dataclass
class ShearFlow:
    """Uniform simple shear ``U = (rate y, 0, 0)`` on the unit cavity."""

    grid: AxisProjectedGrid

    def velocity(self, rate: float = 2.0) -> CellField:
        """Velocity whose gradient is exactly ``rate`` in ``dUx/dy``."""
        data = torch.zeros(
            self.grid.num_cells, 3, dtype=DTYPE, device=self.grid.device
        )
        data[:, 0] = rate * self.grid.cell_centers[:, 1]
        special: dict[PatchName, BoundaryCondition] = {
            Patch.Y_MINUS: DirichletBC(
                torch.zeros(3, dtype=DTYPE, device=self.grid.device)
            ),
            Patch.Y_PLUS: DirichletBC(
                torch.tensor(
                    [rate, 0.0, 0.0], dtype=DTYPE, device=self.grid.device
                )
            ),
        }
        field = CellField(
            self.grid, data, dimVelocity, name=FieldName("U")
        ).with_boundary_conditions(zero_gradient_conditions(self.grid, special))
        return correct_boundary(field)

    def conditions(
        self, special: dict[PatchName, BoundaryCondition] | None = None
    ) -> dict[PatchName, BoundaryCondition]:
        """Zero-gradient patches with ``special`` overrides."""
        return zero_gradient_conditions(self.grid, special)

    def phi(self, value: float = 0.0) -> FaceField:
        """Constant face flux."""
        return FaceField.filled(
            self.grid, dimVolumetricFlux, value, name=FieldName("phi")
        )

    def scalar(
        self,
        name: str,
        value: float | Tensor,
        dimension: PhlowerDimensionTensor,
        special: dict[PatchName, BoundaryCondition] | None = None,
        *,
        corrected: bool = True,
    ) -> CellField:
        """Scalar with zero-gradient patches, corrected unless asked not."""
        field = CellField.uniform(
            self.grid,
            value,
            dimension,
            name=name,  # type: ignore[arg-type]
        ).with_boundary_conditions(zero_gradient_conditions(self.grid, special))
        return correct_boundary(field) if corrected else field

    def nu(self, value: float = NU) -> CellField:
        """Molecular viscosity."""
        return self.scalar("nu", value, dimViscosity)

    def state(
        self,
        *,
        k: float | None = None,
        epsilon: float | None = None,
        omega: float | None = None,
        nu_tilda: float | None = None,
        distance: float | None = None,
        nu: float = NU,
    ) -> TurbulenceState:
        """Turbulence state with the requested uniform fields."""
        values = {
            K: (k, dimTurbulentKineticEnergy),
            EPSILON: (epsilon, dimTurbulentDissipationRate),
            OMEGA: (omega, dimSpecificDissipationRate),
            NU_TILDA: (nu_tilda, dimViscosity),
        }
        return TurbulenceState(
            nu=self.nu(nu),
            transported={
                name: self.scalar(name, value, dimension)
                for name, (value, dimension) in values.items()
                if value is not None
            },
            wall_distance=None
            if distance is None
            else torch.full(
                (self.grid.num_cells,),
                distance,
                dtype=DTYPE,
                device=self.grid.device,
            ),
        )


@pytest.fixture
def flow() -> ShearFlow:
    return ShearFlow(make_grid())


@pytest.fixture
def fine_flow() -> ShearFlow:
    """The same flow on an 8 by 8 grid."""
    return ShearFlow(make_grid((8, 8, 1)))


@pytest.fixture
def flow_on() -> Callable[[AxisProjectedGrid], ShearFlow]:
    """Build the shear flow on a given grid, for example one moved by CUDA."""
    return ShearFlow
