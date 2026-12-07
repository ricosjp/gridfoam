"""Temperature equation assembly and solution, and the ``alphat`` refresh."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.fields import uniform_viscosity
from tests.helpers.grids import make_grid
from tests.helpers.term_weights import assert_weights_partition, unit_weights
from torch import Tensor

from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.flow import InletOutletBC
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.conditions.wall import AlphatWallFunctionBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.equation.context import TimeLevel
from gridfoam.equation.weighted import WeightedEquation
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.config.property import BoussinesqConfig, RadiationConfig
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import FieldName
from gridfoam.meta.term_names import (
    EquationKey,
    TermName,
    ddt_name,
    div_name,
    laplacian_name,
    source_name,
)
from gridfoam.physics.heat.radiation import (
    create_radiation_state,
    temperature_radiation_matrix,
)
from gridfoam.physics.heat.temperature import (
    TemperatureEquation,
    refresh_alphat,
)
from gridfoam.utils.dimensions import (
    DimensionMismatchError,
    dimless,
    dimTemperature,
    dimViscosity,
    dimVolumetricFlux,
)

DTYPE = torch.float64
T_COLD, T_HOT = 300.0, 310.0


def _heat(**overrides: object) -> BoussinesqConfig:
    data: dict[str, object] = {
        "beta": 0.01,
        "TRef": T_COLD,
        "Pr": 0.7,
        "Prt": 0.85,
        "g": (0.0, -9.81, 0.0),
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


def _walls() -> dict[PatchName, BoundaryCondition]:
    """Fixed ``T_COLD`` and ``T_HOT`` on the lower and upper y walls."""
    return {
        Patch.Y_MINUS: DirichletBC(torch.tensor(T_COLD, dtype=DTYPE)),
        Patch.Y_PLUS: DirichletBC(torch.tensor(T_HOT, dtype=DTYPE)),
    }


def _ramp(grid: IGrid) -> CellField:
    """``T = 300 + 10 y`` with exact Dirichlet values on the y walls."""
    field = CellField(
        grid,
        T_COLD + (T_HOT - T_COLD) * grid.cell_centers[:, 1],
        dimTemperature,
        name=FieldName("T"),
    ).with_boundary_conditions(_conditions(grid, _walls()))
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


def _laminar(schemes: FvDiscretization, grid: IGrid) -> TemperatureEquation:
    """Pure conduction with ``nu = 1`` and no flux, eddy term or radiation."""
    return TemperatureEquation(
        schemes, _phi(grid), uniform_viscosity(grid, 1.0), None, _heat()
    )


class TestErrorHandling:
    @pytest.mark.untyped_input
    def test_vector_viscosity_is_rejected_on_assembly(self) -> None:
        grid = make_grid()
        nu = CellField.zeros(grid, dimViscosity, (3,), name=FieldName("nu"))
        equation = TemperatureEquation(None, _phi(grid), nu, None, _heat())  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="viscosity must be a scalar"):
            equation.assemble(_uniform_t(grid))

    def test_dimensionless_viscosity_is_rejected_on_construction(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        nu = CellField.uniform(grid, 1.0, dimless, name=FieldName("nu"))
        with pytest.raises(DimensionMismatchError):
            TemperatureEquation(schemes, _phi(grid), nu, None, _heat())

    def test_field_not_named_t_is_rejected(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        field = _uniform_t(grid).with_name(FieldName("theta"))
        with pytest.raises(ValueError, match="requires the field name T"):
            _laminar(schemes, grid).assemble(field)

    def test_dimensionless_temperature_is_rejected(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        with pytest.raises(DimensionMismatchError):
            _laminar(schemes, grid).assemble(
                _uniform_t(grid).with_dimension(dimless)
            )

    def test_dimensionless_flux_is_rejected(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        phi = _phi(grid).with_dimension(dimless)
        equation = TemperatureEquation(
            schemes, phi, uniform_viscosity(grid, 1.0), None, _heat()
        )
        with pytest.raises(DimensionMismatchError):
            equation.assemble(_uniform_t(grid))

    def test_alphat_wall_function_without_k_is_rejected(self) -> None:
        grid = make_grid()
        alphat = _viscosity(grid, 0.0, "alphat").with_boundary_conditions(
            _conditions(grid, {Patch.Y_MINUS: AlphatWallFunctionBC()})
        )
        with pytest.raises(ValueError, match="alphatWallFunction requires k"):
            refresh_alphat(
                alphat,
                _phi(grid),
                uniform_viscosity(grid, 1e-3),
                _viscosity(grid, 1.0),
                None,
                _heat(),
            )


class TestNumerics:
    def test_refresh_alphat_divides_the_eddy_viscosity_by_prt(self) -> None:
        grid = make_grid()
        alphat = _viscosity(grid, 9.0, "alphat").with_boundary_conditions(
            _conditions(grid)
        )
        eddy = _viscosity(grid, 1.7)
        updated = refresh_alphat(
            alphat,
            _phi(grid),
            uniform_viscosity(grid, 1e-3),
            eddy,
            None,
            _heat(Prt=0.85),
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
        updated = refresh_alphat(
            alphat,
            _phi(grid),
            uniform_viscosity(grid, 1e-3),
            None,
            None,
            _heat(),
        )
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
            alphat,
            _phi(grid),
            uniform_viscosity(grid, 1e-3),
            _viscosity(grid, 1.0),
            k,
            _heat(),
        )
        assert updated.boundary is not None
        assert updated.boundary.values is not None
        block = grid.patches[Patch.Y_MINUS][0]
        wall = updated.boundary.values.psi.on_patch(block)
        torch.testing.assert_close(wall, torch.zeros_like(wall))

    def test_equation_is_named_temperature_and_assembles_four_terms(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        equation = _laminar(schemes, grid)
        terms = equation.assemble(
            _uniform_t(grid).store_old_time(0.1), TimeLevel(0.1)
        )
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
        ids=["molecular", "eddy", "alphat-over-eddy", "double-molecular"],
    )
    def test_effective_diffusivity_adds_molecular_and_turbulent_parts(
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
                uniform_viscosity(grid, nu),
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
        source = _laminar(schemes, grid).assemble(_uniform_t(grid))[
            source_name(FieldName("T"))
        ]
        torch.testing.assert_close(source.D(), torch.zeros_like(source.D()))
        torch.testing.assert_close(
            source.source, torch.zeros_like(source.source)
        )

    def test_source_term_is_the_radiation_matrix(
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
            schemes,
            _phi(grid),
            uniform_viscosity(grid, 1.0),
            None,
            _heat(),
            radiation=state,
        )
        field = _uniform_t(grid, 2.0)
        source = equation.assemble(field)[source_name(FieldName("T"))]
        expected = temperature_radiation_matrix(field, state, _heat())
        assert torch.all(source.D() != 0.0)
        torch.testing.assert_close(source.D(), expected.D())
        torch.testing.assert_close(source.source, expected.source)

    @pytest.mark.parametrize(
        ("flux", "face_value"),
        [(-1.0, 350.0), (1.0, T_COLD)],
        ids=["inflow-takes-inlet-value", "outflow-keeps-cell-value"],
    )
    def test_correct_applies_inlet_outlet_by_flux_direction(
        self, schemes: FvDiscretization, flux: float, face_value: float
    ) -> None:
        grid = make_grid()
        field = _uniform_t(
            grid,
            T_COLD,
            {Patch.X_PLUS: InletOutletBC(torch.tensor(350.0, dtype=DTYPE))},
            corrected=False,
        )
        equation = TemperatureEquation(
            schemes,
            _phi(grid, flux),
            uniform_viscosity(grid, 1.0),
            None,
            _heat(),
        )
        corrected = equation.correct(field)
        assert corrected.boundary is not None
        assert corrected.boundary.values is not None
        block = grid.patches[Patch.X_PLUS][0]
        face = corrected.boundary.values.psi.on_patch(block)
        torch.testing.assert_close(face, torch.full_like(face, face_value))

    def test_zero_diffusion_weight_leaves_only_the_time_derivative(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        field = _uniform_t(grid).store_old_time(0.2)
        weights: dict[tuple[EquationKey, TermName], Tensor] = {
            (
                EquationName.TEMPERATURE,
                laplacian_name(FieldName("T"), FieldName("alphaEff")),
            ): (torch.tensor(0.0)),
        }
        weighted = WeightedEquation(_laminar(schemes, grid), weights).matrix(
            field, TimeLevel(0.2)
        )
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
        result = WeightedEquation(
            TemperatureEquation(
                schemes, _phi(grid), uniform_viscosity(grid, 0.7), None, _heat()
            )
        ).solve(guess, solution)
        torch.testing.assert_close(
            result.field.data, _ramp(grid).data, rtol=1e-9, atol=1e-9
        )

    def test_transient_uniform_temperature_is_stationary(
        self, schemes: FvDiscretization, solution: SolverProvider
    ) -> None:
        grid = make_grid()
        field = _uniform_t(grid, 321.0).store_old_time(0.1)
        result = WeightedEquation(
            TemperatureEquation(
                schemes, _phi(grid), uniform_viscosity(grid, 0.7), None, _heat()
            )
        ).solve(field, solution, time=TimeLevel(0.1))
        torch.testing.assert_close(
            result.field.data, torch.full_like(result.field.data, 321.0)
        )

    def test_term_weight_sensitivities_sum_to_zero(
        self,
        schemes: FvDiscretization,
        relaxed_solution: SolverProvider,
        dt: float | None,
    ) -> None:
        """Convection, turbulent diffusion and P1 radiation on a wavy ``T``.

        Every assembled term must carry a weight, so scaling all of them
        together leaves the relaxed solution unchanged.
        """
        grid = make_grid()
        centers = grid.cell_centers
        data = (
            T_COLD + 10.0 * centers[:, 1] + 2.0 * torch.sin(6.0 * centers[:, 0])
        )
        field = correct_boundary(
            CellField(
                grid, data, dimTemperature, name=FieldName("T")
            ).with_boundary_conditions(_conditions(grid, _walls()))
        )
        radiation = RadiationConfig.model_validate(
            {"model": "P1", "a": 1.0, "e": 1.0, "sigma": 1e-8}
        )
        equation = TemperatureEquation(
            schemes,
            _phi(grid, 0.05),
            uniform_viscosity(grid, 1e-2),
            _viscosity(grid, 1e-3),
            _heat(),
            radiation=create_radiation_state(grid, radiation),
        )
        names = equation.assemble(
            equation.correct(field.store_old_time(1.0)), TimeLevel(1.0)
        )
        weights = unit_weights(equation.name, names)
        if dt is not None:
            field = field.store_old_time(dt)
        solved = (
            WeightedEquation(equation, weights)
            .solve(field, relaxed_solution, time=TimeLevel(dt))
            .field
        )
        assert_weights_partition(weights, [solved.data])
