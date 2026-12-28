"""Laminar kinematic viscosity laws and the molecular viscosity selector."""

from __future__ import annotations

import math

import pytest
import torch
from pydantic import TypeAdapter
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.fields import is_empty_patch
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.config.property import TransportConfig, TurbulenceConfig
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.field_names import TEMPERATURE, VELOCITY, FieldName
from gridfoam.physics.flow.viscosity import (
    kinematic_viscosity,
    molecular_viscosity,
    strain_rate,
    viscosity_from_fields,
)
from gridfoam.utils.dimensions import (
    DimensionMismatchError,
    PhlowerDimensionTensor,
    dimless,
    dimTemperature,
    dimVelocity,
    dimViscosity,
)

DTYPE = torch.float64
ADAPTER: TypeAdapter[TransportConfig] = TypeAdapter(TransportConfig)
TURBULENCE: TypeAdapter[TurbulenceConfig] = TypeAdapter(TurbulenceConfig)


def _model(**data: object) -> TransportConfig:
    return ADAPTER.validate_python(data)


def _velocity(grid: IGrid) -> CellField:
    return CellField.zeros(grid, dimVelocity, (3,), name=FieldName("U"))


def _shear_gradient(grid: IGrid, rate: float) -> Tensor:
    """``dU_x/dy = rate`` in every cell, giving strain rate ``rate``."""
    gradient = torch.zeros(grid.num_cells, 3, 3, dtype=grid.dtype)
    gradient[:, 0, 1] = rate
    return gradient


def _temperature(
    grid: IGrid,
    value: float,
    *,
    name: str = "T",
    dimension: PhlowerDimensionTensor | None = None,
) -> CellField:
    return CellField.uniform(
        grid,
        value,
        dimTemperature if dimension is None else dimension,
        name=FieldName(name),
    )


def _nu(
    model: TransportConfig,
    rate: float,
    grid: IGrid | None = None,
    *,
    temperature: CellField | None = None,
    previous: CellField | None = None,
) -> Tensor:
    grid = grid or make_grid()
    return kinematic_viscosity(
        model,
        _velocity(grid),
        gradient=_shear_gradient(grid, rate),
        temperature=temperature,
        previous=previous,
    ).data


BIRD = {"nu0": 0.5, "nuInf": 0.05, "k": 2.0, "n": 0.6, "a": 2.0}
CROSS = {"nu0": 0.4, "nuInf": 0.02, "m": 3.0, "n": 1.5}
HERSCHEL = {"k": 0.1, "n": 0.7, "tau0": 0.3, "nu0": 5.0}
CASSON = {"m": 0.01, "tau0": 0.2, "nuMin": 0.05, "nuMax": 3.0}
POWER = {"k": 0.2, "n": 0.5, "nuMin": 0.05, "nuMax": 1.0}
ARRHENIUS = {"alpha": 0.02, "Talpha": 300.0}


def _seed(value: int) -> torch.Generator:
    return torch.Generator().manual_seed(value)


class TestErrorHandling:
    """Invalid fields and gradients are rejected."""

    def test_scalar_velocity_is_rejected(self) -> None:
        grid = make_grid()
        scalar = CellField.zeros(grid, dimVelocity, name=FieldName("U"))
        with pytest.raises(ValueError, match="vector velocity"):
            kinematic_viscosity(_model(type="Newtonian", nu=1.0), scalar)

    def test_dimensionless_velocity_is_rejected(self) -> None:
        grid = make_grid()
        wrong = CellField.zeros(grid, dimless, (3,), name=FieldName("U"))
        with pytest.raises(DimensionMismatchError, match="velocity"):
            kinematic_viscosity(_model(type="Newtonian", nu=1.0), wrong)

    @pytest.mark.parametrize("cells", [3, 17])
    def test_gradient_not_covering_every_cell_is_rejected(
        self, cells: int
    ) -> None:
        grid = make_grid()
        gradient = torch.zeros(cells, 3, 3, dtype=DTYPE)
        with pytest.raises(ValueError, match="must have shape"):
            kinematic_viscosity(
                _model(type="CrossPowerLaw", **CROSS),
                _velocity(grid),
                gradient=gradient,
            )

    def test_stored_arrhenius_viscosity_without_one_value_per_cell_is_rejected(
        self,
    ) -> None:
        grid = make_grid()
        model = _model(type="ArrheniusNewtonian", nu=0.1, **ARRHENIUS)
        stored = CellField(
            grid, torch.ones(grid.num_cells, 2, dtype=DTYPE), dimViscosity
        )
        with pytest.raises(ValueError, match="one value per cell"):
            kinematic_viscosity(model, _velocity(grid), previous=stored)

    def test_arrhenius_temperature_with_another_name_is_rejected(self) -> None:
        grid = make_grid()
        model = _model(type="ArrheniusNewtonian", nu=0.1, **ARRHENIUS)
        with pytest.raises(ValueError, match="reads 'T'"):
            kinematic_viscosity(
                model,
                _velocity(grid),
                temperature=_temperature(grid, 300.0, name="theta"),
            )

    def test_arrhenius_vector_temperature_is_rejected(self) -> None:
        grid = make_grid()
        model = _model(type="ArrheniusNewtonian", nu=0.1, **ARRHENIUS)
        vector = CellField.zeros(
            grid, dimTemperature, (3,), name=FieldName("T")
        )
        with pytest.raises(ValueError, match="scalar cell field"):
            kinematic_viscosity(model, _velocity(grid), temperature=vector)

    def test_arrhenius_dimensionless_temperature_is_rejected(self) -> None:
        grid = make_grid()
        model = _model(type="ArrheniusNewtonian", nu=0.1, **ARRHENIUS)
        with pytest.raises(DimensionMismatchError):
            kinematic_viscosity(
                model,
                _velocity(grid),
                temperature=_temperature(grid, 300.0, dimension=dimless),
            )


class TestNumerics:
    """Strain rate, viscosity laws and their Arrhenius scaling."""

    @pytest.mark.parametrize("rate", [0.0, 0.5, 3.0, -2.0])
    def test_strain_rate_of_simple_shear_is_its_rate(self, rate: float) -> None:
        gradient = _shear_gradient(make_grid(), rate)
        torch.testing.assert_close(
            strain_rate(gradient),
            torch.full((16,), abs(rate), dtype=DTYPE),
        )

    def test_rigid_rotation_has_no_strain(self) -> None:
        gradient = torch.zeros(2, 3, 3, dtype=DTYPE)
        gradient[:, 0, 1], gradient[:, 1, 0] = -1.5, 1.5
        torch.testing.assert_close(
            strain_rate(gradient), torch.zeros(2, dtype=DTYPE)
        )

    def test_strain_rate_has_a_finite_slope_at_rest(self) -> None:
        gradient = torch.zeros(1, 3, 3, dtype=DTYPE, requires_grad=True)
        strain_rate(gradient).sum().backward()
        assert gradient.grad is not None
        assert bool(torch.isfinite(gradient.grad).all())

    def test_strain_rate_of_isotropic_expansion_is_sqrt_six_times_rate(
        self,
    ) -> None:
        gradient = 2.0 * torch.eye(3, dtype=DTYPE).expand(1, 3, 3)
        torch.testing.assert_close(
            strain_rate(gradient),
            torch.tensor([2.0 * math.sqrt(6.0)], dtype=DTYPE),
        )

    def test_transposed_gradient_gives_the_same_rate(self) -> None:
        gradient = torch.randn(5, 3, 3, dtype=DTYPE, generator=_seed(0))
        torch.testing.assert_close(
            strain_rate(gradient), strain_rate(gradient.transpose(-1, -2))
        )

    @pytest.mark.parametrize("rate", [0.0, 0.1, 1.0, 10.0])
    def test_newtonian_viscosity_is_constant(self, rate: float) -> None:
        nu = _nu(_model(type="Newtonian", nu=0.07), rate)
        torch.testing.assert_close(nu, torch.full_like(nu, 0.07))

    @pytest.mark.parametrize("rate", [0.0, 0.3, 1.0, 20.0])
    def test_bird_carreau_matches_its_formula(self, rate: float) -> None:
        nu = _nu(_model(type="BirdCarreau", **BIRD), rate)
        expected = 0.05 + (0.5 - 0.05) * (1.0 + (2.0 * rate) ** 2.0) ** (
            (0.6 - 1.0) / 2.0
        )
        assert float(nu[0]) == pytest.approx(expected)

    @pytest.mark.parametrize("rate", [0.0, 0.3, 1.0, 20.0])
    def test_cross_power_law_matches_its_formula(self, rate: float) -> None:
        nu = _nu(_model(type="CrossPowerLaw", **CROSS), rate)
        expected = (0.4 - 0.02) / (1.0 + (3.0 * rate) ** 1.5) + 0.02
        assert float(nu[0]) == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("rate", "expected"),
        [
            (0.01, 1.0),
            (1.0, 0.2),
            (4.0, 0.1),
            (1.0e6, 0.05),
        ],
        ids=["clipped-high", "interior", "interior-2", "clipped-low"],
    )
    def test_power_law_is_clipped_to_its_bounds(
        self, rate: float, expected: float
    ) -> None:
        velocity = _velocity(make_grid())
        nu = viscosity_from_fields(
            _model(type="powerLaw", **POWER),
            {VELOCITY: velocity},
            gradient=lambda field: _shear_gradient(field.grid, rate),
        )
        assert float(nu.data[0]) == pytest.approx(expected)

    @pytest.mark.parametrize("rate", [0.5, 2.0, 30.0])
    def test_herschel_bulkley_matches_its_capped_formula(
        self, rate: float
    ) -> None:
        nu = _nu(_model(type="HerschelBulkley", **HERSCHEL), rate)
        expected = min(5.0, (0.3 + 0.1 * rate**0.7) / rate)
        assert float(nu[0]) == pytest.approx(expected)

    def test_herschel_bulkley_is_capped_at_rest(self) -> None:
        nu = _nu(_model(type="HerschelBulkley", **HERSCHEL), 0.0)
        torch.testing.assert_close(nu, torch.full_like(nu, 5.0))

    @pytest.mark.parametrize(
        ("rate", "clip"),
        [(0.05, "max"), (1.0, None), (1e4, "min")],
        ids=["yielding", "interior", "high-rate"],
    )
    def test_casson_matches_its_clipped_formula(
        self, rate: float, clip: str | None
    ) -> None:
        nu = _nu(_model(type="Casson", **CASSON), rate)
        raw = (math.sqrt(0.2 / rate) + math.sqrt(0.01)) ** 2
        expected = {"max": 3.0, "min": 0.05, None: raw}[clip]
        assert float(nu[0]) == pytest.approx(expected)

    def test_casson_at_rest_is_capped(self) -> None:
        nu = _nu(_model(type="Casson", **CASSON), 0.0)
        torch.testing.assert_close(nu, torch.full_like(nu, 3.0))

    def test_constant_strain_function_ignores_the_rate(self) -> None:
        model = _model(
            type="strainRateFunction",
            function={"type": "constant", "value": 0.25},
        )
        nu = _nu(model, 7.0)
        torch.testing.assert_close(nu, torch.full_like(nu, 0.25))

    @pytest.mark.parametrize("rate", [0.0, 1.0, 2.5])
    def test_polynomial_strain_function_sums_its_terms(
        self, rate: float
    ) -> None:
        model = _model(
            type="strainRateFunction",
            function={
                "type": "polynomial",
                "coeffs": [[0.1, 0.0], [0.02, 1.0], [0.003, 2.0]],
            },
        )
        expected = 0.1 + 0.02 * rate + 0.003 * rate**2
        assert float(_nu(model, rate)[0]) == pytest.approx(expected)

    def test_viscosity_field_is_a_named_scalar_with_viscosity_dimension(
        self,
    ) -> None:
        grid = make_grid()
        nu = kinematic_viscosity(
            _model(type="Newtonian", nu=1.0), _velocity(grid)
        )
        assert nu.dimension == dimViscosity
        assert nu.name == "nu"
        assert nu.data.shape == (grid.num_cells,)

    def test_missing_gradient_is_computed_from_the_velocity(self) -> None:
        grid = make_grid()
        conditions: dict[PatchName, EmptyBC | ZeroGradientBC | DirichletBC] = {}
        for name in grid.patches:
            if is_empty_patch(grid, name):
                conditions[name] = EmptyBC()
            elif name in (Patch.Y_MINUS, Patch.Y_PLUS):
                wall = 0.0 if name == Patch.Y_MINUS else 1.0
                conditions[name] = DirichletBC(
                    torch.tensor([2.0 * wall, 0.0, 0.0], dtype=DTYPE)
                )
            else:
                conditions[name] = ZeroGradientBC()
        data = torch.zeros(grid.num_cells, 3, dtype=DTYPE)
        data[:, 0] = 2.0 * grid.cell_centers[:, 1]
        velocity = correct_boundary(
            CellField(
                grid, data, dimVelocity, name=FieldName("U")
            ).with_boundary_conditions(conditions)
        )
        nu = kinematic_viscosity(
            _model(type="CrossPowerLaw", **CROSS), velocity
        ).data
        expected = (0.4 - 0.02) / (1.0 + (3.0 * 2.0) ** 1.5) + 0.02
        torch.testing.assert_close(nu, torch.full_like(nu, expected))

    def test_shear_thinning_viscosity_is_differentiable_in_the_gradient(
        self,
    ) -> None:
        grid = make_grid()
        gradient = _shear_gradient(grid, 1.0).requires_grad_()
        nu = kinematic_viscosity(
            _model(type="CrossPowerLaw", **CROSS),
            _velocity(grid),
            gradient=gradient,
        ).data
        nu.sum().backward()
        assert gradient.grad is not None
        assert float(gradient.grad[:, 0, 1].max()) < 0.0

    @pytest.mark.gpu
    @pytest.mark.parametrize(
        "model",
        [
            {"type": "BirdCarreau", **BIRD},
            {"type": "HerschelBulkley", **HERSCHEL},
            {"type": "Casson", **CASSON},
        ],
        ids=["bird-carreau", "herschel-bulkley", "casson"],
    )
    def test_rate_dependent_laws_match_cuda(
        self, model: dict[str, object]
    ) -> None:
        config = _model(**model)

        def run(grid: IGrid) -> Tensor:
            gradient = _shear_gradient(grid, 1.7).to(grid.device)
            return kinematic_viscosity(
                config, _velocity(grid), gradient=gradient
            ).data

        assert_matches_cuda(run, make_grid())

    def test_rate_free_law_needs_no_gradient(self) -> None:
        grid = make_grid()
        model = _model(
            type="strainRateFunction",
            function={"type": "constant", "value": 0.3},
        )
        nu = kinematic_viscosity(model, _velocity(grid)).data
        torch.testing.assert_close(nu, torch.full_like(nu, 0.3))

    @pytest.mark.parametrize("temperature", [280.0, 300.0, 340.0])
    def test_arrhenius_newtonian_scales_by_the_exponential_factor(
        self, temperature: float
    ) -> None:
        grid = make_grid()
        model = _model(type="ArrheniusNewtonian", nu=0.1, **ARRHENIUS)
        nu = _nu(model, 0.0, grid, temperature=_temperature(grid, temperature))
        expected = 0.1 * math.exp(-0.02 * (temperature - 300.0))
        assert float(nu[0]) == pytest.approx(expected)

    def test_arrhenius_without_temperature_leaves_the_base_viscosity(
        self,
    ) -> None:
        model = _model(type="ArrheniusNewtonian", nu=0.1, **ARRHENIUS)
        nu = _nu(model, 0.0)
        torch.testing.assert_close(nu, torch.full_like(nu, 0.1))

    def test_arrhenius_stored_newtonian_viscosity_is_scaled_again(self) -> None:
        grid = make_grid()
        model = _model(type="ArrheniusNewtonian", nu=0.1, **ARRHENIUS)
        hot = _temperature(grid, 320.0)
        first = kinematic_viscosity(model, _velocity(grid), temperature=hot)
        second = kinematic_viscosity(
            model, _velocity(grid), temperature=hot, previous=first
        )
        factor = math.exp(-0.02 * 20.0)
        assert float(second.data[0]) == pytest.approx(
            float(first.data[0]) * factor
        )

    @pytest.mark.parametrize(
        ("kind", "base"),
        [
            ("ArrheniusBirdCarreau", {"type": "BirdCarreau", **BIRD}),
            ("ArrheniusCrossPowerLaw", {"type": "CrossPowerLaw", **CROSS}),
            (
                "ArrheniusHerschelBulkley",
                {"type": "HerschelBulkley", **HERSCHEL},
            ),
            ("ArrheniusCasson", {"type": "Casson", **CASSON}),
        ],
    )
    def test_generalized_arrhenius_models_multiply_the_base_law(
        self, kind: str, base: dict[str, object]
    ) -> None:
        grid = make_grid()
        hot = _temperature(grid, 310.0)
        scaled = _nu(
            _model(**{**base, "type": kind}, **ARRHENIUS),
            1.3,
            grid,
            temperature=hot,
        )
        plain = _nu(_model(**base), 1.3, grid)
        torch.testing.assert_close(scaled, plain * math.exp(-0.02 * 10.0))

    def test_stored_viscosity_is_ignored_by_generalized_arrhenius_models(
        self,
    ) -> None:
        grid = make_grid()
        model = _model(type="ArrheniusCrossPowerLaw", **CROSS, **ARRHENIUS)
        junk = CellField.uniform(grid, 99.0, dimViscosity)
        with_previous = _nu(
            model,
            1.0,
            grid,
            temperature=_temperature(grid, 300.0),
            previous=junk,
        )
        without = _nu(model, 1.0, grid, temperature=_temperature(grid, 300.0))
        torch.testing.assert_close(with_previous, without)

    def test_arrhenius_reads_a_custom_field_name(self) -> None:
        grid = make_grid()
        model = _model(
            type="ArrheniusNewtonian", nu=0.1, field="theta", **ARRHENIUS
        )
        fields = {
            VELOCITY: _velocity(grid),
            TEMPERATURE: _temperature(grid, 300.0),
            FieldName("theta"): _temperature(grid, 310.0, name="theta"),
        }

        def unexpected_gradient(_: CellField) -> Tensor:
            pytest.fail("Newtonian viscosity needs no velocity gradient")

        nu = viscosity_from_fields(
            model,
            fields,
            gradient=unexpected_gradient,
            previous=CellField.uniform(grid, 0.4, dimViscosity),
        )
        assert float(nu.data[0]) == pytest.approx(0.4 * math.exp(-0.2))

    def test_arrhenius_accepts_an_unnamed_temperature(self) -> None:
        grid = make_grid()
        model = _model(type="ArrheniusNewtonian", nu=0.1, **ARRHENIUS)
        unnamed = CellField.uniform(grid, 310.0, dimTemperature)
        nu = _nu(model, 0.0, grid, temperature=unnamed)
        assert float(nu[0]) == pytest.approx(0.1 * math.exp(-0.2))

    def test_molecular_viscosity_keeps_the_stored_value_for_other_models(
        self,
    ) -> None:
        grid = make_grid()
        nu = CellField.uniform(grid, 1e-3, dimViscosity, name=FieldName("nu"))
        model = TURBULENCE.validate_python(
            {"simulationType": "RAS", "model": "kEpsilon"}
        )
        assert molecular_viscosity(model, nu, _velocity(grid), None) is nu

    def test_molecular_viscosity_rebuilds_a_generalized_newtonian_law(
        self,
    ) -> None:
        grid = make_grid()
        model = TURBULENCE.validate_python(
            {
                "simulationType": "laminar",
                "model": "generalizedNewtonian",
                "viscosity": {"type": "CrossPowerLaw", **CROSS},
            }
        )
        stored = CellField.uniform(
            grid, 1e-3, dimViscosity, name=FieldName("nu")
        )
        nu = molecular_viscosity(
            model, stored, _velocity(grid), _shear_gradient(grid, 2.0)
        )
        expected = 0.02 + (0.4 - 0.02) / (1.0 + (3.0 * 2.0) ** 1.5)
        torch.testing.assert_close(nu.data, torch.full_like(nu.data, expected))
