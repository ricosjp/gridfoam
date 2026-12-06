"""Boussinesq density ratio, absolute pressure, buoyancy fluxes and source."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.config.property import BoussinesqConfig
from gridfoam.meta.enums import BoundaryKind
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.field_names import FieldName
from gridfoam.physics.heat.buoyancy import (
    absolute_pressure,
    buoyancy_source,
    density_ratio,
    hydrostatic_flux,
    pressure_flux,
)
from gridfoam.utils.dimensions import (
    DimensionMismatchError,
    dimKinematicPressure,
    dimless,
    dimTemperature,
)

DTYPE = torch.float64
T_COLD, T_HOT = 300.0, 310.0
BETA = 0.01
# d(rhok)/dy for the linear temperature ramp, and g * that slope.
RHOK_SLOPE = -BETA * (T_HOT - T_COLD)
GY = -9.81


def _heat(**overrides: object) -> BoussinesqConfig:
    data: dict[str, object] = {
        "beta": BETA,
        "TRef": T_COLD,
        "Pr": 0.7,
        "Prt": 0.85,
        "g": (0.0, GY, 0.0),
    }
    data.update(overrides)
    return BoussinesqConfig.model_validate(data)


def _conditions(
    grid: IGrid,
    special: dict[PatchName, BoundaryCondition] | None = None,
) -> dict[PatchName, BoundaryCondition]:
    overrides = {} if special is None else special
    return {
        name: (
            EmptyBC()
            if name in (Patch.Z_MINUS, Patch.Z_PLUS)
            else overrides.get(name, ZeroGradientBC())
        )
        for name in grid.patches
    }


def _ramp(grid: IGrid) -> CellField:
    """``T = 300 + 10 y`` with exact Dirichlet values on the y walls."""
    scalar = lambda value: torch.tensor(value, dtype=DTYPE)  # noqa: E731
    field = CellField(
        grid,
        T_COLD + (T_HOT - T_COLD) * grid.cell_centers[:, 1],
        dimTemperature,
        name=FieldName("T"),
    ).with_boundary_conditions(
        _conditions(
            grid,
            {
                Patch.Y_MINUS: DirichletBC(scalar(T_COLD)),
                Patch.Y_PLUS: DirichletBC(scalar(T_HOT)),
            },
        )
    )
    return correct_boundary(field)


def _uniform_t(
    grid: IGrid, value: float = T_COLD, *, corrected: bool = True
) -> CellField:
    field = CellField.uniform(
        grid, value, dimTemperature, name=FieldName("T")
    ).with_boundary_conditions(_conditions(grid))
    return correct_boundary(field) if corrected else field


def _pressure(grid: IGrid, value: float = 0.0) -> CellField:
    field = CellField.uniform(
        grid, value, dimKinematicPressure, name=FieldName("p_rgh")
    ).with_boundary_conditions(_conditions(grid))
    return correct_boundary(field)


def _domain_block_values(
    face: FaceField, grid: IGrid
) -> list[tuple[Tensor, Tensor, Tensor]]:
    """``(values, area vectors, face points)`` of every domain patch."""
    out = []
    for blocks in grid.patches.values():
        for block in blocks:
            if block.kind is not BoundaryKind.DOMAIN:
                continue
            points = grid.boundary_centers(block.kind, block.side)[block.idx]
            values = face.on_patch(block)
            out.append((values, block.Sf, points))
    return out


class TestErrorHandling:
    def test_density_ratio_rejects_a_dimensionless_temperature(self) -> None:
        grid = make_grid()
        field = _uniform_t(grid).with_dimension(dimless)
        with pytest.raises(DimensionMismatchError):
            density_ratio(field, _heat())

    def test_density_ratio_rejects_a_vector_temperature(self) -> None:
        grid = make_grid()
        field = CellField.zeros(
            grid, dimTemperature, (3,), name=FieldName("T")
        ).with_boundary_conditions(_conditions(grid))
        with pytest.raises(ValueError, match="must be a scalar cell field"):
            density_ratio(field, _heat())


class TestNumerics:
    @pytest.mark.parametrize("beta", [0.0, 0.01, -0.02])
    def test_density_ratio_is_linear_in_temperature(self, beta: float) -> None:
        grid = make_grid()
        field = _ramp(grid)
        ratio = density_ratio(field, _heat(beta=beta))
        torch.testing.assert_close(
            ratio.data, 1.0 - beta * (field.data - T_COLD)
        )
        assert ratio.name == "rhok"
        assert ratio.dimension == dimless

    def test_density_ratio_follows_the_boundary_temperature(self) -> None:
        grid = make_grid()
        ratio = density_ratio(_ramp(grid), _heat())
        assert ratio.boundary is not None
        assert ratio.boundary.values is not None
        values = _domain_block_values(ratio.boundary.values.psi, grid)
        faces = [v for v, sf, _ in values if sf.abs().sum() > 0]
        edges = {round(float(v.mean()), 9) for v in faces}
        assert 1.0 in edges
        assert round(1.0 - BETA * (T_HOT - T_COLD), 9) in edges

    def test_density_ratio_corrects_an_uncorrected_temperature_first(
        self,
    ) -> None:
        grid = make_grid()
        field = _uniform_t(grid, T_HOT, corrected=False)
        assert field.boundary is not None
        assert field.boundary.values is None
        ratio = density_ratio(field, _heat())
        torch.testing.assert_close(
            ratio.data,
            torch.full_like(ratio.data, 1.0 - BETA * (T_HOT - T_COLD)),
        )

    @pytest.mark.parametrize("h_ref", [0.0, 2.0])
    def test_absolute_pressure_adds_the_hydrostatic_part(
        self, h_ref: float
    ) -> None:
        # gh = g.x - g.(|g|/|g|) hRef = -9.81 (y - hRef)
        grid = make_grid()
        temperature = _ramp(grid)
        heat = _heat(hRef=h_ref)
        absolute = absolute_pressure(_pressure(grid, 3.0), temperature, heat)
        y = grid.cell_centers[:, 1]
        rhok = 1.0 + RHOK_SLOPE * y
        expected = 3.0 + rhok * GY * (y - h_ref)
        torch.testing.assert_close(absolute.data, expected)
        assert absolute.name == "p"
        assert absolute.dimension == dimKinematicPressure

    def test_absolute_pressure_without_gravity_is_the_solved_pressure(
        self,
    ) -> None:
        grid = make_grid()
        heat = _heat(g=(0.0, 0.0, 0.0), hRef=5.0)
        absolute = absolute_pressure(_pressure(grid, 2.0), _ramp(grid), heat)
        torch.testing.assert_close(
            absolute.data, torch.full_like(absolute.data, 2.0)
        )

    def test_hydrostatic_flux_on_internal_faces(
        self, schemes: FvDiscretization
    ) -> None:
        # -ghf * snGrad(rhok) * |Sf| = -g.x_f * slope * Sf_y
        grid = make_grid()
        flux = hydrostatic_flux(_ramp(grid), _heat(), schemes)
        internal = grid.internal
        y = grid.face_centers[internal.single_idx][:, 1]
        expected = -(GY * y) * RHOK_SLOPE * internal.Sf_s[:, 1]
        torch.testing.assert_close(flux.single, expected)

    def test_hydrostatic_flux_on_domain_faces(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        flux = hydrostatic_flux(_ramp(grid), _heat(), schemes)
        checked = 0
        for values, sf, points in _domain_block_values(flux, grid):
            expected = -(GY * points[:, 1]) * RHOK_SLOPE * sf[:, 1]
            torch.testing.assert_close(values, expected)
            checked += int(sf.abs().sum() > 0)
        assert checked == 4

    def test_uniform_temperature_has_no_hydrostatic_flux(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        flux = hydrostatic_flux(_uniform_t(grid), _heat(), schemes)
        torch.testing.assert_close(flux.single, torch.zeros_like(flux.single))

    def test_pressure_flux_scales_by_the_reciprocal_diagonal(self) -> None:
        grid = make_grid()
        r_auf = FaceField.filled(grid, dimless, 2.0)
        hydrostatic = FaceField.filled(grid, dimless, 3.0)
        flux = pressure_flux(r_auf, hydrostatic)
        torch.testing.assert_close(
            flux.single, torch.full_like(flux.single, 6.0)
        )
        for values, _, _ in _domain_block_values(flux, grid):
            torch.testing.assert_close(values, torch.full_like(values, 6.0))

    def test_buoyancy_source_points_along_gravity_times_stratification(
        self, schemes: FvDiscretization
    ) -> None:
        # Reconstruction gives -g (y) slope = -(g y)(slope) in the y direction.
        grid = make_grid()
        source = buoyancy_source(_ramp(grid), _heat(), schemes)
        expected = torch.zeros(grid.num_cells, 3, dtype=DTYPE)
        expected[:, 1] = -(GY * grid.cell_centers[:, 1]) * RHOK_SLOPE
        torch.testing.assert_close(source, expected)

    @pytest.mark.gpu
    def test_buoyancy_source_matches_cuda(
        self, schemes: FvDiscretization
    ) -> None:
        def run(grid: IGrid) -> Tensor:
            return buoyancy_source(_ramp(grid), _heat(), schemes)

        assert_matches_cuda(run, make_grid())
