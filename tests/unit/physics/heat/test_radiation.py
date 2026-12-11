"""P1 incident radiation and its temperature source."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from tests.helpers.term_weights import assert_weights_partition, unit_weights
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
from gridfoam.equation.context import SolvePass, SolverContext, TimeLevel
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
    dissipation_name,
    laplacian_name,
    source_name,
)
from gridfoam.physics.heat.radiation import (
    RadiationEquation,
    RadiationState,
    correct_radiation,
    create_radiation_state,
    temperature_radiation_matrix,
)
from gridfoam.utils.dimensions import (
    DimensionMismatchError,
    dimEnergyFlux,
    dimless,
    dimTemperature,
    dimVolumetricFlux,
)

DTYPE = torch.float64


def _config(**overrides: object) -> RadiationConfig:
    data: dict[str, object] = {"model": "P1"}
    data.update(overrides)
    return RadiationConfig.model_validate(data)


def _heat(rho_cp: float = 1.0) -> BoussinesqConfig:
    return BoussinesqConfig.model_validate(
        {"beta": 0.0, "TRef": 300.0, "Pr": 1.0, "Prt": 1.0, "rhoCpRef": rho_cp}
    )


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


def _temperature(grid: IGrid, value: float) -> CellField:
    field = CellField.uniform(
        grid, value, dimTemperature, name=FieldName("T")
    ).with_boundary_conditions(_conditions(grid))
    return correct_boundary(field)


def _incident(
    grid: IGrid,
    value: float = 0.0,
    special: dict[PatchName, BoundaryCondition] | None = None,
) -> CellField:
    field = CellField.uniform(
        grid, value, dimEnergyFlux, name=FieldName("G")
    ).with_boundary_conditions(_conditions(grid, special))
    return correct_boundary(field)


def _phi(grid: IGrid) -> FaceField:
    return FaceField.filled(grid, dimVolumetricFlux, 0.0, name=FieldName("phi"))


def _state(grid: IGrid, config: RadiationConfig, g: float) -> RadiationState:
    state = create_radiation_state(grid, config, _incident(grid, g))
    assert state is not None
    return state


class TestErrorHandling:
    def test_unsupported_model_is_rejected(self) -> None:
        config = _config().model_copy(update={"model": "fvDOM"})
        with pytest.raises(ValueError, match="unsupported radiation model"):
            create_radiation_state(make_grid(), config)

    def test_dimensionless_incident_field_is_rejected_by_the_state(
        self,
    ) -> None:
        grid = make_grid()
        field = _incident(grid).with_dimension(dimless)
        with pytest.raises(DimensionMismatchError):
            create_radiation_state(grid, _config(), field)

    def test_dimensionless_temperature_is_rejected_by_the_equation(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        field = _temperature(grid, 300.0).with_dimension(dimless)
        with pytest.raises(DimensionMismatchError):
            RadiationEquation(_config(), field, _phi(grid), schemes)

    def test_incident_field_not_named_g_is_rejected(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        equation = RadiationEquation(
            _config(), _temperature(grid, 300.0), _phi(grid), schemes
        )
        with pytest.raises(ValueError, match="requires the field name G"):
            equation.assemble(_incident(grid).with_name(FieldName("Q")))

    def test_dimensionless_incident_field_is_rejected_on_assembly(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        equation = RadiationEquation(
            _config(), _temperature(grid, 300.0), _phi(grid), schemes
        )
        with pytest.raises(DimensionMismatchError):
            equation.assemble(_incident(grid).with_dimension(dimless))

    def test_temperature_source_rejects_an_incident_field_not_named_g(
        self,
    ) -> None:
        grid = make_grid()
        state = _state(grid, _config(), 1.0)
        state.G = state.G.with_name(FieldName("Q"))
        with pytest.raises(ValueError, match="requires the field name G"):
            temperature_radiation_matrix(
                _temperature(grid, 300.0), state, _heat()
            )


class TestNumerics:
    @pytest.mark.parametrize("config", [None, _config(model="none")])
    def test_disabled_radiation_has_no_state(
        self, config: RadiationConfig | None
    ) -> None:
        assert create_radiation_state(make_grid(), config) is None

    def test_default_state_has_zero_incident_radiation_and_flux(self) -> None:
        grid = make_grid()
        state = create_radiation_state(grid, _config())
        assert state is not None
        assert state.G.name == "G"
        assert state.G.dimension == dimEnergyFlux
        assert state.gamma is None
        torch.testing.assert_close(state.G.data, torch.zeros_like(state.G.data))
        torch.testing.assert_close(
            state.qr.single, torch.zeros_like(state.qr.single)
        )

    def test_supplied_incident_field_is_stored_as_is(self) -> None:
        grid = make_grid()
        field = _incident(grid, 4.0)
        state = create_radiation_state(grid, _config(), field)
        assert state is not None
        assert state.G is field

    @pytest.mark.parametrize(
        ("absorptivity", "scatter", "gamma"),
        [(1.0, 0.0, 1.0 / 3.0), (0.5, 0.5, 0.5), (0.0, 2.0, 0.5)],
    )
    def test_diffusion_coefficient_is_the_reciprocal_extinction(
        self,
        schemes: FvDiscretization,
        absorptivity: float,
        scatter: float,
        gamma: float,
    ) -> None:
        # gamma = 1 / (3 a + sigmaEff)
        grid = make_grid()
        equation = RadiationEquation(
            _config(a=absorptivity, sigmaEff=scatter),
            _temperature(grid, 300.0),
            _phi(grid),
            schemes,
        )
        torch.testing.assert_close(
            equation.gamma.data,
            torch.full((grid.num_cells,), gamma, dtype=DTYPE),
        )

    def test_diffusion_coefficient_is_large_but_finite_without_extinction(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        equation = RadiationEquation(
            _config(a=0.0, sigmaEff=0.0),
            _temperature(grid, 300.0),
            _phi(grid),
            schemes,
        )
        assert torch.isfinite(equation.gamma.data).all()
        assert torch.all(equation.gamma.data > 1e10)

    def test_equation_is_named_radiation_and_assembles_three_terms(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        equation = RadiationEquation(
            _config(a=1.0), _temperature(grid, 300.0), _phi(grid), schemes
        )
        terms = equation.assemble(_incident(grid))
        assert equation.name is EquationName.RADIATION
        assert set(terms) == {
            laplacian_name(FieldName("G"), FieldName("gammaRad")),
            dissipation_name(FieldName("G")),
            source_name(FieldName("G")),
        }

    def test_emission_source_and_absorption_diagonal_match_p1(
        self, schemes: FvDiscretization
    ) -> None:
        # Positive-diagonal form: -laplacian + Sp(a) = V (4 e sigma T^4 + E).
        grid = make_grid()
        config = _config(a=0.5, e=0.25, E=3.0, sigma=2.0)
        terms = RadiationEquation(
            config, _temperature(grid, 2.0), _phi(grid), schemes
        ).assemble(_incident(grid))
        volume = grid.cell_volumes
        torch.testing.assert_close(
            terms[source_name(FieldName("G"))].source,
            volume * (4.0 * 0.25 * 2.0 * 2.0**4 + 3.0),
        )
        torch.testing.assert_close(
            terms[dissipation_name(FieldName("G"))].D(), 0.5 * volume
        )

    def test_relaxed_p1_with_dic_matches_unrelaxed_solution(
        self, schemes: FvDiscretization
    ) -> None:
        """Equation relaxation and PCG+DIC require a positive diagonal."""
        from gridfoam.meta.config import FvSolutionConfig

        grid = make_grid()
        config = _config(a=2.0, e=1.5, E=0.5, sigma=1e-3)
        temperature = _temperature(grid, 3.0)
        expected = (4.0 * 1.5 * 1e-3 * 3.0**4 + 0.5) / 2.0
        relaxed = SolverProvider(
            FvSolutionConfig.model_validate(
                {
                    "solvers": {
                        "G": {
                            "solver": "PCG",
                            "preconditioner": "DIC",
                            "tolerance": 1e-12,
                            "relTol": 0.0,
                        }
                    },
                    "relaxationFactors": {"equations": {"G": 1.0}},
                }
            )
        )
        state, performance = correct_radiation(
            _state(grid, config, 0.0),
            temperature,
            _phi(grid),
            SolverContext(schemes, relaxed),
            SolvePass(),
        )
        assert performance.converged
        torch.testing.assert_close(
            state.G.data, torch.full((grid.num_cells,), expected, dtype=DTYPE)
        )

    def test_uniform_incident_radiation_balances_emission_and_absorption(
        self, schemes: FvDiscretization, solution: SolverProvider
    ) -> None:
        # With no gradients: a G = 4 e sigma T^4 + E.
        grid = make_grid()
        config = _config(a=2.0, e=1.5, E=0.5, sigma=1e-3)
        temperature = _temperature(grid, 3.0)
        state, performance = correct_radiation(
            _state(grid, config, 0.0),
            temperature,
            _phi(grid),
            SolverContext(schemes, solution),
            SolvePass(),
        )
        expected = (4.0 * 1.5 * 1e-3 * 3.0**4 + 0.5) / 2.0
        torch.testing.assert_close(
            state.G.data, torch.full((grid.num_cells,), expected, dtype=DTYPE)
        )
        assert performance.converged
        assert state.gamma is not None
        torch.testing.assert_close(
            state.qr.single, torch.zeros_like(state.qr.single)
        )

    def test_wall_flux_follows_the_incident_radiation_gradient(
        self, schemes: FvDiscretization, solution: SolverProvider
    ) -> None:
        # a = 0, sigmaEff = 2: gamma = 1/2. Dirichlet G = 0 and 1 on the
        # x walls gives G = x, and qr = -gamma (G_f - G_c) / |d|.
        grid = make_grid()
        config = _config(a=0.0, e=0.0, E=0.0, sigmaEff=2.0)
        start = _incident(
            grid,
            0.0,
            {
                Patch.X_MINUS: DirichletBC(torch.tensor(0.0, dtype=DTYPE)),
                Patch.X_PLUS: DirichletBC(torch.tensor(1.0, dtype=DTYPE)),
            },
        )
        state, _ = correct_radiation(
            create_radiation_state(grid, config, start),  # type: ignore[arg-type]
            _temperature(grid, 300.0),
            _phi(grid),
            SolverContext(schemes, solution),
            SolvePass(),
        )
        torch.testing.assert_close(
            state.G.data, grid.cell_centers[:, 0], rtol=1e-9, atol=1e-9
        )
        for patch, expected in ((Patch.X_PLUS, -0.5), (Patch.X_MINUS, 0.5)):
            block = grid.patches[patch][0]
            flux = state.qr.on_patch(block)
            torch.testing.assert_close(
                flux,
                torch.full_like(flux, expected),
                rtol=1e-8,
                atol=1e-8,
            )
        block = grid.patches[Patch.Y_PLUS][0]
        flux = state.qr.on_patch(block)
        torch.testing.assert_close(
            flux, torch.zeros_like(flux), rtol=0.0, atol=1e-9
        )

    def test_zero_source_weight_removes_the_emission(
        self, schemes: FvDiscretization, solution: SolverProvider
    ) -> None:
        grid = make_grid()
        config = _config(a=1.0, e=1.0, E=1.0, sigma=1.0)
        weights: dict[tuple[EquationKey, TermName], Tensor] = {
            (EquationName.RADIATION, source_name(FieldName("G"))): torch.tensor(
                0.0
            )
        }
        state, _ = correct_radiation(
            _state(grid, config, 5.0),
            _temperature(grid, 3.0),
            _phi(grid),
            SolverContext(schemes, solution, operators=weights),
            SolvePass(),
        )
        torch.testing.assert_close(
            state.G.data, torch.zeros_like(state.G.data), atol=1e-12, rtol=0
        )

    @pytest.mark.parametrize("config", [None, _config(model="none")])
    def test_temperature_source_vanishes_when_radiation_is_off(
        self, config: RadiationConfig | None
    ) -> None:
        grid = make_grid()
        state = (
            None
            if config is None
            else RadiationState(
                config, _incident(grid, 1.0), FaceField.zeros(grid, dimless)
            )
        )
        matrix = temperature_radiation_matrix(
            _temperature(grid, 300.0), state, _heat()
        )
        torch.testing.assert_close(matrix.D(), torch.zeros_like(matrix.D()))
        torch.testing.assert_close(
            matrix.source, torch.zeros_like(matrix.source)
        )

    def test_temperature_source_is_the_linearized_emission(self) -> None:
        # a=1, e=1/2, E=2, sigma=1, T=2, G=3, rhoCp=4:
        #   Rp = 4 e sigma = 2, Sp = 4 Rp T^3 / rhoCp = 16,
        #   Su = (a G - E + 3 Rp T^4) / rhoCp = 97 / 4.
        grid = make_grid()
        state = _state(grid, _config(a=1.0, e=0.5, E=2.0, sigma=1.0), 3.0)
        matrix = temperature_radiation_matrix(
            _temperature(grid, 2.0), state, _heat(4.0)
        )
        volume = grid.cell_volumes
        torch.testing.assert_close(matrix.D(), 16.0 * volume)
        torch.testing.assert_close(matrix.source, 97.0 / 4.0 * volume)

    @pytest.mark.gpu
    def test_temperature_source_matches_cuda(self) -> None:
        def run(grid: IGrid) -> Tensor:
            state = _state(grid, _config(a=1.0, e=0.5, E=2.0, sigma=1.0), 3.0)
            matrix = temperature_radiation_matrix(
                _temperature(grid, 2.0), state, _heat(4.0)
            )
            return torch.stack([matrix.D(), matrix.source])

        assert_matches_cuda(run, make_grid())

    def test_term_weight_sensitivities_sum_to_zero(
        self,
        schemes: FvDiscretization,
        relaxed_solution: SolverProvider,
        dt: float | None,
    ) -> None:
        """P1 incident radiation driven by a wavy ``T`` with fixed y walls.

        Every assembled term must carry a weight, so scaling all of them
        together leaves the relaxed solution unchanged.
        """
        grid = make_grid()
        centers = grid.cell_centers
        data = (
            300.0 + 10.0 * centers[:, 1] + 2.0 * torch.sin(6.0 * centers[:, 0])
        )
        walls: dict[PatchName, BoundaryCondition] = {
            Patch.Y_MINUS: DirichletBC(torch.tensor(300.0, dtype=DTYPE)),
            Patch.Y_PLUS: DirichletBC(torch.tensor(310.0, dtype=DTYPE)),
        }
        temperature = correct_boundary(
            CellField(
                grid, data, dimTemperature, name=FieldName("T")
            ).with_boundary_conditions(_conditions(grid, walls))
        )
        config = _config(a=1.0, e=1.0, sigma=1e-8)
        equation = RadiationEquation(config, temperature, _phi(grid), schemes)
        state = create_radiation_state(grid, config)
        assert state is not None
        field = state.G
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
