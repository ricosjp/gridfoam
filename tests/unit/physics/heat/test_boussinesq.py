"""Boussinesq buoyancy and the temperature equation."""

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
from gridfoam.boundary.conditions.flow import InletOutletBC
from gridfoam.boundary.conditions.types import BoundaryCondition
from gridfoam.boundary.conditions.wall import AlphatWallFunctionBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.interface import IGrid
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.config.property import BoussinesqConfig, RadiationConfig
from gridfoam.meta.enums import BoundaryKind, EquationName
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.field_names import FieldName
from gridfoam.meta.term_names import (
    TermName,
    ddt_name,
    div_name,
    laplacian_name,
    source_name,
)
from gridfoam.physics.heat.boussinesq import (
    TemperatureEquation,
    absolute_pressure,
    as_cell_viscosity,
    buoyancy_source,
    density_ratio,
    hydrostatic_flux,
    pressure_flux,
    refresh_alphat,
    solve_temperature,
)
from gridfoam.physics.heat.radiation import create_radiation_state
from gridfoam.utils.dimensions import (
    DimensionMismatchError,
    dimKinematicPressure,
    dimless,
    dimTemperature,
    dimViscosity,
    dimVolumetricFlux,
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
    grid: IGrid,
    value: float = T_COLD,
    special: dict[PatchName, BoundaryCondition] | None = None,
    *,
    corrected: bool = True,
) -> CellField:
    field = CellField.uniform(
        grid, value, dimTemperature, name=FieldName("T")
    ).with_boundary_conditions(_conditions(grid, special))
    return correct_boundary(field) if corrected else field


def _phi(grid: IGrid, value: float = 0.0) -> FaceField:
    return FaceField.filled(
        grid, dimVolumetricFlux, value, name=FieldName("phi")
    )


def _viscosity(grid: IGrid, value: float, name: str = "nut") -> CellField:
    return CellField.uniform(grid, value, dimViscosity, name=FieldName(name))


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
            values = face.boundary_side(block.kind, block.side)[block.idx]
            out.append((values, block.Sf, points))
    return out


class TestErrorHandling:
    def test_density_ratio_checks_the_temperature_dimension(self) -> None:
        grid = make_grid()
        field = _uniform_t(grid).with_dimension(dimless)
        with pytest.raises(DimensionMismatchError):
            density_ratio(field, _heat())

    def test_density_ratio_requires_a_scalar_temperature(self) -> None:
        grid = make_grid()
        field = CellField.zeros(
            grid, dimTemperature, (3,), name=FieldName("T")
        ).with_boundary_conditions(_conditions(grid))
        with pytest.raises(ValueError, match="must be a scalar cell field"):
            density_ratio(field, _heat())

    def test_vector_viscosity_is_rejected_by_the_equation(self) -> None:
        grid = make_grid()
        nu = CellField.zeros(grid, dimViscosity, (3,), name=FieldName("nu"))
        equation = TemperatureEquation(None, _phi(grid), nu, None, _heat())  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="viscosity must be a scalar"):
            equation.assemble(_uniform_t(grid))

    def test_viscosity_dimension_is_checked(self) -> None:
        grid = make_grid()
        nu = CellField.uniform(grid, 1.0, dimless, name=FieldName("nu"))
        with pytest.raises(DimensionMismatchError):
            as_cell_viscosity(nu, grid)

    def test_temperature_must_be_named_t(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        equation = TemperatureEquation(schemes, _phi(grid), 1.0, None, _heat())
        field = _uniform_t(grid).with_name(FieldName("theta"))
        with pytest.raises(ValueError, match="requires the field name T"):
            equation.assemble(field)

    def test_temperature_dimension_is_checked(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        equation = TemperatureEquation(schemes, _phi(grid), 1.0, None, _heat())
        with pytest.raises(DimensionMismatchError):
            equation.assemble(_uniform_t(grid).with_dimension(dimless))

    def test_flux_dimension_is_checked(self, schemes: FvDiscretization) -> None:
        grid = make_grid()
        phi = _phi(grid).with_dimension(dimless)
        equation = TemperatureEquation(schemes, phi, 1.0, None, _heat())
        with pytest.raises(DimensionMismatchError):
            equation.assemble(_uniform_t(grid))

    def test_alphat_wall_function_requires_the_turbulent_energy(self) -> None:
        grid = make_grid()
        alphat = _viscosity(grid, 0.0, "alphat").with_boundary_conditions(
            _conditions(grid, {Patch.Y_MINUS: AlphatWallFunctionBC()})
        )
        with pytest.raises(ValueError, match="alphatWallFunction requires k"):
            refresh_alphat(
                alphat, _phi(grid), 1e-3, _viscosity(grid, 1.0), None, _heat()
            )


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

    def test_uncorrected_temperature_is_corrected_first(self) -> None:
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

    def test_as_cell_viscosity_wraps_a_number(self) -> None:
        grid = make_grid()
        nu = as_cell_viscosity(0.25, grid)
        torch.testing.assert_close(
            nu.data, torch.full((grid.num_cells,), 0.25, dtype=DTYPE)
        )
        assert nu.dimension == dimViscosity
        assert nu.boundary is not None
        assert nu.boundary.values is not None
        for values, _, _ in _domain_block_values(nu.boundary.values.psi, grid):
            torch.testing.assert_close(values, torch.full_like(values, 0.25))

    def test_as_cell_viscosity_keeps_a_field(self) -> None:
        grid = make_grid()
        nu = _viscosity(grid, 0.4)
        assert as_cell_viscosity(nu, grid) is nu

    def test_refresh_alphat_divides_the_eddy_viscosity_by_prt(self) -> None:
        grid = make_grid()
        alphat = _viscosity(grid, 9.0, "alphat").with_boundary_conditions(
            _conditions(grid)
        )
        eddy = _viscosity(grid, 1.7)
        updated = refresh_alphat(
            alphat, _phi(grid), 1e-3, eddy, None, _heat(Prt=0.85)
        )
        torch.testing.assert_close(
            updated.data, torch.full_like(updated.data, 2.0)
        )
        assert updated.boundary is not None
        assert updated.boundary.values is not None

    def test_refresh_alphat_is_zero_without_an_eddy_viscosity(self) -> None:
        grid = make_grid()
        alphat = _viscosity(grid, 9.0, "alphat").with_boundary_conditions(
            _conditions(grid)
        )
        updated = refresh_alphat(alphat, _phi(grid), 1e-3, None, None, _heat())
        torch.testing.assert_close(updated.data, torch.zeros_like(updated.data))

    def test_refresh_alphat_wall_function_vanishes_without_turbulence(
        self,
    ) -> None:
        grid = make_grid()
        alphat = _viscosity(grid, 0.0, "alphat").with_boundary_conditions(
            _conditions(grid, {Patch.Y_MINUS: AlphatWallFunctionBC()})
        )
        k = _viscosity(grid, 0.0, "k")
        updated = refresh_alphat(
            alphat, _phi(grid), 1e-3, _viscosity(grid, 1.0), k, _heat()
        )
        assert updated.boundary is not None
        assert updated.boundary.values is not None
        block = grid.patches[Patch.Y_MINUS][0]
        wall = updated.boundary.values.psi.boundary_side(
            block.kind, block.side
        )[block.idx]
        torch.testing.assert_close(wall, torch.zeros_like(wall))

    def test_equation_terms_and_identity(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        equation = TemperatureEquation(schemes, _phi(grid), 1.0, None, _heat())
        terms = equation.assemble(_uniform_t(grid).store_old_time(0.1), dt=0.1)
        assert equation.name is EquationName.TEMPERATURE
        assert set(terms) == {
            ddt_name(FieldName("T")),
            div_name(FieldName("T")),
            laplacian_name(FieldName("T"), FieldName("alphaEff")),
            source_name(FieldName("T")),
        }

    @pytest.mark.parametrize(
        ("molecular", "eddy", "alphat", "alpha"),
        [
            (0.7, None, None, 1.0),
            (0.7, 0.85, None, 2.0),
            (0.7, 0.85, 4.0, 5.0),
            (1.4, None, None, 2.0),
        ],
    )
    def test_effective_diffusivity(
        self,
        schemes: FvDiscretization,
        molecular: float,
        eddy: float | None,
        alphat: float | None,
        alpha: float,
    ) -> None:
        # alphaEff = nu / Pr + (alphat or nut / Prt); Pr = 0.7, Prt = 0.85.
        grid = make_grid()
        field = _uniform_t(grid)

        def diag(nu: float, nut: float | None, at: float | None) -> Tensor:
            equation = TemperatureEquation(
                schemes,
                _phi(grid),
                nu,
                None if nut is None else _viscosity(grid, nut),
                _heat(),
                alphat=None if at is None else _viscosity(grid, at, "alphat"),
            )
            return equation.assemble(field)[
                laplacian_name(FieldName("T"), FieldName("alphaEff"))
            ].D()

        unit = diag(0.7, None, None)
        torch.testing.assert_close(diag(molecular, eddy, alphat), alpha * unit)

    def test_without_radiation_the_source_vanishes(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        equation = TemperatureEquation(schemes, _phi(grid), 1.0, None, _heat())
        source = equation.assemble(_uniform_t(grid))[
            source_name(FieldName("T"))
        ]
        torch.testing.assert_close(source.D(), torch.zeros_like(source.D()))
        torch.testing.assert_close(
            source.source, torch.zeros_like(source.source)
        )

    def test_radiation_state_feeds_the_source(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        state = create_radiation_state(
            grid,
            RadiationConfig.model_validate(
                {"model": "P1", "a": 1.0, "e": 1.0, "sigma": 1.0}
            ),
        )
        equation = TemperatureEquation(
            schemes, _phi(grid), 1.0, None, _heat(), radiation=state
        )
        source = equation.assemble(_uniform_t(grid, 2.0))[
            source_name(FieldName("T"))
        ]
        assert torch.all(source.D() != 0.0)

    def test_inflow_applies_the_inlet_temperature(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        field = _uniform_t(
            grid,
            T_COLD,
            {Patch.X_PLUS: InletOutletBC(torch.tensor(350.0, dtype=DTYPE))},
            corrected=False,
        )
        equation = TemperatureEquation(
            schemes, _phi(grid, -1.0), 1.0, None, _heat()
        )
        corrected = equation.correct(field)
        assert corrected.boundary is not None
        assert corrected.boundary.values is not None
        block = grid.patches[Patch.X_PLUS][0]
        face = corrected.boundary.values.psi.boundary_side(
            block.kind, block.side
        )[block.idx]
        torch.testing.assert_close(face, torch.full_like(face, 350.0))

    def test_outflow_keeps_the_cell_temperature(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        field = _uniform_t(
            grid,
            T_COLD,
            {Patch.X_PLUS: InletOutletBC(torch.tensor(350.0, dtype=DTYPE))},
            corrected=False,
        )
        equation = TemperatureEquation(
            schemes, _phi(grid, 1.0), 1.0, None, _heat()
        )
        corrected = equation.correct(field)
        assert corrected.boundary is not None
        assert corrected.boundary.values is not None
        block = grid.patches[Patch.X_PLUS][0]
        face = corrected.boundary.values.psi.boundary_side(
            block.kind, block.side
        )[block.idx]
        torch.testing.assert_close(face, torch.full_like(face, T_COLD))

    def test_weights_scale_the_temperature_terms(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        field = _uniform_t(grid).store_old_time(0.2)
        weights: dict[tuple[EquationName, TermName], Tensor] = {
            (
                EquationName.TEMPERATURE,
                laplacian_name(FieldName("T"), FieldName("alphaEff")),
            ): (torch.tensor(0.0)),
        }
        weighted = TemperatureEquation(
            schemes, _phi(grid), 1.0, None, _heat(), operators=weights
        ).matrix(field, dt=0.2)
        torch.testing.assert_close(weighted.D(), grid.cell_volumes / 0.2)

    def test_steady_conduction_gives_the_linear_profile(
        self, schemes: FvDiscretization, solution: SolverProvider
    ) -> None:
        grid = make_grid()
        guess = correct_boundary(
            _ramp(grid).with_data(
                torch.full((grid.num_cells,), T_COLD, dtype=DTYPE)
            )
        )
        result = TemperatureEquation(
            schemes, _phi(grid), 0.7, None, _heat()
        ).solve(guess, solution)
        torch.testing.assert_close(
            result.field.data, _ramp(grid).data, rtol=1e-9, atol=1e-9
        )

    def test_solve_temperature_matches_the_equation(
        self, schemes: FvDiscretization, solution: SolverProvider
    ) -> None:
        grid = make_grid()
        guess = correct_boundary(
            _ramp(grid).with_data(
                torch.full((grid.num_cells,), T_COLD, dtype=DTYPE)
            )
        )
        solved, performance = solve_temperature(
            guess,
            _phi(grid),
            0.7,
            _viscosity(grid, 0.0),
            _heat(),
            schemes,
            solution,
            dt=None,
            r_delta_t=None,
            memory=None,
            final=False,
        )
        torch.testing.assert_close(
            solved.data, _ramp(grid).data, rtol=1e-9, atol=1e-9
        )
        assert performance.converged

    def test_transient_uniform_temperature_is_stationary(
        self, schemes: FvDiscretization, solution: SolverProvider
    ) -> None:
        grid = make_grid()
        field = _uniform_t(grid, 321.0).store_old_time(0.1)
        result = TemperatureEquation(
            schemes, _phi(grid), 0.7, None, _heat()
        ).solve(field, solution, dt=0.1)
        torch.testing.assert_close(
            result.field.data, torch.full_like(result.field.data, 321.0)
        )
