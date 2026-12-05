"""Eddy viscosity closures and the molecular viscosity selector."""

from __future__ import annotations

import math

import pytest
import torch
from pydantic import TypeAdapter
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config.property import (
    SmagorinskyTurbulence,
    TurbulenceConfig,
)
from gridfoam.meta.field_names import EPSILON, NU_TILDA, FieldName, K
from gridfoam.physics.flow.viscosity import molecular_viscosity
from gridfoam.physics.turbulence.delta import cube_root_vol_delta
from gridfoam.physics.turbulence.eddy_viscosity import (
    like_scalar,
    require_distance,
)
from gridfoam.physics.turbulence.registry import (
    turbulent_viscosity,
)
from gridfoam.utils.dimensions import (
    DimensionMismatchError,
    dimless,
    dimTurbulentDissipationRate,
    dimTurbulentKineticEnergy,
    dimVelocity,
    dimViscosity,
)

DTYPE = torch.float64
ADAPTER: TypeAdapter[TurbulenceConfig] = TypeAdapter(TurbulenceConfig)
NU = 1e-3


def _model(model: str, kind: str = "RAS", **extra: object) -> TurbulenceConfig:
    return ADAPTER.validate_python(
        {"simulationType": kind, "model": model, **extra}
    )


def _viscosity(
    model: TurbulenceConfig,
    nu: CellField,
    *,
    k: CellField | None = None,
    epsilon: CellField | None = None,
    nu_tilda: CellField | None = None,
    delta: Tensor | None = None,
    wall_distance: Tensor | None = None,
    gradient: Tensor | None = None,
) -> CellField:
    """``turbulent_viscosity`` with the transported fields as keywords."""
    fields = {K: k, EPSILON: epsilon, NU_TILDA: nu_tilda}
    return turbulent_viscosity(
        model,
        nu,
        transported={
            name: value for name, value in fields.items() if value is not None
        },
        delta=delta,
        wall_distance=wall_distance,
        gradient=gradient,
    )


def _nu(grid: IGrid, value: float = NU) -> CellField:
    return CellField.uniform(grid, value, dimViscosity, name=FieldName("nu"))


def _k(grid: IGrid, value: float) -> CellField:
    return CellField.uniform(
        grid, value, dimTurbulentKineticEnergy, name=FieldName("k")
    )


def _epsilon(grid: IGrid, value: float) -> CellField:
    return CellField.uniform(
        grid, value, dimTurbulentDissipationRate, name=FieldName("epsilon")
    )


def _nu_tilda(grid: IGrid, value: float) -> CellField:
    return CellField.uniform(
        grid, value, dimViscosity, name=FieldName("nuTilda")
    )


def _shear(grid: IGrid, rate: float) -> Tensor:
    """Gradient of ``U = (rate y, 0, 0)``."""
    gradient = torch.zeros(grid.num_cells, 3, 3, dtype=DTYPE)
    gradient[:, 0, 1] = rate
    return gradient


def _diagonal(grid: IGrid, entries: tuple[float, float, float]) -> Tensor:
    gradient = torch.zeros(grid.num_cells, 3, 3, dtype=DTYPE)
    for index, value in enumerate(entries):
        gradient[:, index, index] = value
    return gradient


def _full(grid: IGrid, value: float) -> Tensor:
    return torch.full((grid.num_cells,), value, dtype=DTYPE)


class TestErrorHandling:
    @pytest.mark.parametrize(
        ("model", "kind", "needs"),
        [
            ("kEpsilon", "RAS", "requires k"),
            ("realizableKE", "RAS", "requires k"),
        ],
    )
    def test_missing_turbulent_kinetic_energy(
        self, model: str, kind: str, needs: str
    ) -> None:
        grid = make_grid()
        with pytest.raises(ValueError, match=needs):
            _viscosity(
                _model(model, kind),
                _nu(grid),
                epsilon=_epsilon(grid, 1.0),
                gradient=_shear(grid, 1.0),
            )

    @pytest.mark.parametrize("model", ["kEpsilon", "realizableKE"])
    def test_missing_dissipation_rate(self, model: str) -> None:
        grid = make_grid()
        with pytest.raises(ValueError, match="requires epsilon"):
            _viscosity(
                _model(model),
                _nu(grid),
                k=_k(grid, 1.0),
                gradient=_shear(grid, 1.0),
            )

    def test_missing_modified_viscosity(self) -> None:
        grid = make_grid()
        with pytest.raises(ValueError, match="requires nuTilda"):
            _viscosity(_model("SpalartAllmaras"), _nu(grid))

    @pytest.mark.parametrize(
        ("model", "kind"),
        [
            ("realizableKE", "RAS"),
            ("Smagorinsky", "LES"),
            ("WALE", "LES"),
            ("sigma", "LES"),
        ],
    )
    def test_missing_velocity_gradient(self, model: str, kind: str) -> None:
        grid = make_grid()
        with pytest.raises(ValueError, match="requires grad"):
            _viscosity(
                _model(model, kind),
                _nu(grid),
                k=_k(grid, 1.0),
                epsilon=_epsilon(grid, 1.0),
            )

    @pytest.mark.parametrize(
        ("kwargs", "name", "model"),
        [
            ({"nu": "dimless"}, "nu", "kEpsilon"),
            ({"k": "dimless"}, "k", "kEpsilon"),
            ({"epsilon": "dimless"}, "epsilon", "kEpsilon"),
            ({"nu_tilda": "dimless"}, "nuTilda", "SpalartAllmaras"),
        ],
    )
    def test_dimensions_are_checked(
        self, kwargs: dict[str, str], name: str, model: str
    ) -> None:
        grid = make_grid()
        fields = {
            "nu": _nu(grid),
            "k": _k(grid, 1.0),
            "epsilon": _epsilon(grid, 1.0),
            "nu_tilda": _nu_tilda(grid, 1.0),
        }
        (wrong,) = kwargs
        fields[wrong] = fields[wrong].with_dimension(dimless)
        nu = fields.pop("nu")
        with pytest.raises(DimensionMismatchError, match=name):
            _viscosity(
                _model(model),
                nu,
                k=fields["k"],
                epsilon=fields["epsilon"],
                nu_tilda=fields["nu_tilda"],
            )

    @pytest.mark.parametrize("size", [1, 15, 17])
    @pytest.mark.untyped_input
    def test_les_delta_needs_one_value_per_cell(self, size: int) -> None:
        grid = make_grid()
        with pytest.raises(ValueError, match="delta must have one value"):
            _viscosity(
                _model("Smagorinsky", "LES"),
                _nu(grid),
                gradient=_shear(grid, 1.0),
                delta=torch.ones(size, dtype=DTYPE),
            )

    def test_missing_wall_distance(self) -> None:
        with pytest.raises(ValueError, match="requires the wall distance"):
            require_distance(None, _nu(make_grid()))

    @pytest.mark.parametrize("shape", [(3,), (17,), (16, 1), (1, 16)])
    @pytest.mark.untyped_input
    def test_wall_distance_shape(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(ValueError, match="wall distance shape"):
            require_distance(torch.ones(shape, dtype=DTYPE), _nu(make_grid()))


class TestNumerics:
    @pytest.mark.parametrize(
        ("k", "epsilon", "cmu"),
        [(1.0, 1.0, 0.09), (0.5, 2.0, 0.09), (3.0, 0.7, 0.1)],
    )
    def test_k_epsilon_viscosity(
        self, k: float, epsilon: float, cmu: float
    ) -> None:
        grid = make_grid()
        nut = _viscosity(
            _model("kEpsilon", Cmu=cmu),
            _nu(grid),
            k=_k(grid, k),
            epsilon=_epsilon(grid, epsilon),
        )
        torch.testing.assert_close(nut.data, _full(grid, cmu * k * k / epsilon))
        assert nut.name == "nut"
        assert nut.dimension == dimViscosity

    def test_k_epsilon_follows_the_cell_values(self) -> None:
        grid = make_grid()
        k = torch.linspace(0.1, 2.0, grid.num_cells, dtype=DTYPE)
        epsilon = torch.linspace(3.0, 0.5, grid.num_cells, dtype=DTYPE)
        nut = _viscosity(
            _model("kEpsilon"),
            _nu(grid),
            k=_k(grid, 1.0).with_data(k),
            epsilon=_epsilon(grid, 1.0).with_data(epsilon),
        )
        torch.testing.assert_close(nut.data, 0.09 * k * k / epsilon)

    @pytest.mark.parametrize(
        ("model", "kind"),
        [
            ("kEpsilon", "RAS"),
            ("realizableKE", "RAS"),
            ("SpalartAllmaras", "RAS"),
            ("Smagorinsky", "LES"),
        ],
    )
    def test_switched_off_models_give_zero(self, model: str, kind: str) -> None:
        grid = make_grid()
        nut = _viscosity(_model(model, kind, turbulence=False), _nu(grid))
        torch.testing.assert_close(nut.data, _full(grid, 0.0))

    @pytest.mark.parametrize(
        "model",
        [
            {"simulationType": "laminar"},
            {
                "simulationType": "laminar",
                "model": "generalizedNewtonian",
                "viscosity": {
                    "type": "CrossPowerLaw",
                    "nu0": 0.4,
                    "nuInf": 0.02,
                    "m": 3.0,
                    "n": 1.5,
                },
            },
        ],
    )
    def test_laminar_models_give_zero(self, model: dict[str, object]) -> None:
        grid = make_grid()
        nut = turbulent_viscosity(ADAPTER.validate_python(model), _nu(grid))
        torch.testing.assert_close(nut.data, _full(grid, 0.0))

    def test_realizable_without_strain_uses_the_constant_a0(self) -> None:
        # Zero gradient: Cmu = 1 / A0, so nut = k^2 / (A0 epsilon).
        grid = make_grid()
        nut = _viscosity(
            _model("realizableKE", A0=4.0),
            _nu(grid),
            k=_k(grid, 2.0),
            epsilon=_epsilon(grid, 0.5),
            gradient=torch.zeros(grid.num_cells, 3, 3, dtype=DTYPE),
        )
        torch.testing.assert_close(nut.data, _full(grid, 4.0 / (4.0 * 0.5)))

    @pytest.mark.parametrize("rate", [0.5, 2.0, 10.0])
    def test_realizable_in_simple_shear(self, rate: float) -> None:
        # |S| = |W| = rate, As = 3 / sqrt(2): Cmu = 1 / (A0 + As rate k/eps).
        grid = make_grid()
        k, epsilon, a0 = 1.5, 0.8, 4.0
        nut = _viscosity(
            _model("realizableKE", A0=a0),
            _nu(grid),
            k=_k(grid, k),
            epsilon=_epsilon(grid, epsilon),
            gradient=_shear(grid, rate),
        )
        cmu = 1.0 / (a0 + 3.0 / math.sqrt(2.0) * rate * k / epsilon)
        torch.testing.assert_close(
            nut.data, _full(grid, cmu * k * k / epsilon), rtol=1e-8, atol=0
        )

    def test_realizable_viscosity_decreases_with_the_strain_rate(self) -> None:
        grid = make_grid()

        def value(rate: float) -> float:
            return float(
                _viscosity(
                    _model("realizableKE"),
                    _nu(grid),
                    k=_k(grid, 1.0),
                    epsilon=_epsilon(grid, 1.0),
                    gradient=_shear(grid, rate),
                ).data[0]
            )

        assert value(0.0) > value(1.0) > value(5.0) > 0.0

    @pytest.mark.parametrize(
        ("ratio", "fv1"), [(0.0, 0.0), (7.1, 0.5), (1e4, 1.0)]
    )
    def test_spalart_allmaras_wall_damping(
        self, ratio: float, fv1: float
    ) -> None:
        # nut = nuTilda fv1 with fv1 = 1/2 at chi = Cv1 and 1 for large chi.
        grid = make_grid()
        nut = _viscosity(
            _model("SpalartAllmaras", Cv1=7.1),
            _nu(grid),
            nu_tilda=_nu_tilda(grid, ratio * NU),
        )
        torch.testing.assert_close(
            nut.data, _full(grid, fv1 * ratio * NU), rtol=1e-6, atol=0
        )

    @pytest.mark.parametrize("tilde", [0.0, 1e-3])
    def test_spalart_allmaras_stays_finite_without_molecular_viscosity(
        self, tilde: float
    ) -> None:
        # chi = nuTilda / max(nu, SMALL), as in the transport equation.
        grid = make_grid()
        nut = _viscosity(
            _model("SpalartAllmaras"),
            _nu(grid, 0.0),
            nu_tilda=_nu_tilda(grid, tilde),
        )
        torch.testing.assert_close(
            nut.data, _full(grid, tilde), rtol=1e-12, atol=0
        )

    @pytest.mark.parametrize(
        ("model", "kind"),
        [("Smagorinsky", "LES"), ("WALE", "LES"), ("sigma", "LES")],
    )
    def test_les_viscosity_vanishes_without_a_gradient_field(
        self, model: str, kind: str
    ) -> None:
        grid = make_grid()
        nut = _viscosity(
            _model(model, kind),
            _nu(grid),
            gradient=torch.zeros(grid.num_cells, 3, 3, dtype=DTYPE),
        )
        torch.testing.assert_close(
            nut.data, _full(grid, 0.0), atol=1e-12, rtol=0
        )

    @pytest.mark.parametrize("rate", [1.0, 4.0])
    def test_smagorinsky_in_simple_shear(self, rate: float) -> None:
        # k balances production and dissipation: nut = Ck^1.5 d^2 rate/sqrt(Ce).
        grid = make_grid()
        model = _model("Smagorinsky", "LES")
        assert isinstance(model, SmagorinskyTurbulence)
        nut = turbulent_viscosity(model, _nu(grid), gradient=_shear(grid, rate))
        delta = grid.cell_volumes ** (1.0 / 3.0)
        expected = model.ck**1.5 * delta**2 * rate / math.sqrt(model.ce)
        torch.testing.assert_close(nut.data, expected, rtol=1e-9, atol=0)

    def test_smagorinsky_scales_with_the_square_of_the_filter(self) -> None:
        grid = make_grid()
        gradient = _shear(grid, 2.0)
        one = _viscosity(
            _model("Smagorinsky", "LES"),
            _nu(grid),
            gradient=gradient,
            delta=_full(grid, 1.0),
        )
        three = _viscosity(
            _model("Smagorinsky", "LES"),
            _nu(grid),
            gradient=gradient,
            delta=_full(grid, 3.0),
        )
        torch.testing.assert_close(three.data, 9.0 * one.data)

    def test_wale_vanishes_in_pure_shear(self) -> None:
        # The wall-adapting operator sd is zero for simple shear.
        grid = make_grid()
        nut = _viscosity(
            _model("WALE", "LES"), _nu(grid), gradient=_shear(grid, 3.0)
        )
        torch.testing.assert_close(
            nut.data, _full(grid, 0.0), atol=1e-12, rtol=0
        )

    def test_wale_is_positive_for_a_three_dimensional_strain(self) -> None:
        grid = make_grid()
        nut = _viscosity(
            _model("WALE", "LES"),
            _nu(grid),
            gradient=_diagonal(grid, (3.0, -1.0, -2.0)),
        )
        assert torch.all(nut.data > 0.0)

    def test_wale_is_linear_in_the_gradient_and_quadratic_in_the_filter(
        self,
    ) -> None:
        grid = make_grid()
        gradient = _diagonal(grid, (30.0, -10.0, -20.0))
        base = _viscosity(
            _model("WALE", "LES"),
            _nu(grid),
            gradient=gradient,
            delta=_full(grid, 0.1),
        )
        doubled = _viscosity(
            _model("WALE", "LES"),
            _nu(grid),
            gradient=2.0 * gradient,
            delta=_full(grid, 0.1),
        )
        wider = _viscosity(
            _model("WALE", "LES"),
            _nu(grid),
            gradient=gradient,
            delta=_full(grid, 0.2),
        )
        torch.testing.assert_close(
            doubled.data, 2.0 * base.data, rtol=1e-6, atol=0
        )
        torch.testing.assert_close(
            wider.data, 4.0 * base.data, rtol=1e-6, atol=0
        )

    def test_sigma_vanishes_for_two_dimensional_flow(self) -> None:
        grid = make_grid()
        nut = _viscosity(
            _model("sigma", "LES"), _nu(grid), gradient=_shear(grid, 3.0)
        )
        torch.testing.assert_close(
            nut.data, _full(grid, 0.0), atol=1e-6, rtol=0
        )

    def test_sigma_of_a_three_dimensional_strain(self) -> None:
        # Singular values (3, 2, 1): sigma3 (s1 - s2)(s2 - s3) / s1^2 = 1 / 9.
        grid = make_grid()
        model = _model("sigma", "LES", Csigma=1.5)
        nut = _viscosity(
            model,
            _nu(grid),
            gradient=_diagonal(grid, (3.0, 2.0, 1.0)),
            delta=_full(grid, 0.2),
        )
        torch.testing.assert_close(
            nut.data, _full(grid, 0.2**2 * 1.5 / 9.0), rtol=1e-6, atol=0
        )

    @pytest.mark.parametrize("coeff", [1.0, 0.5])
    def test_cube_root_vol_delta(self, coeff: float) -> None:
        volumes = torch.tensor([1.0, 8.0, 27.0], dtype=DTYPE)
        torch.testing.assert_close(
            cube_root_vol_delta(volumes, coeff),
            coeff * torch.tensor([1.0, 2.0, 3.0], dtype=DTYPE),
        )

    def test_default_filter_is_the_cube_root_of_the_cell_volume(self) -> None:
        grid = make_grid()
        gradient = _shear(grid, 2.0)
        model = _model("Smagorinsky", "LES")
        default = turbulent_viscosity(model, _nu(grid), gradient=gradient)
        explicit = _viscosity(
            model,
            _nu(grid),
            gradient=gradient,
            delta=cube_root_vol_delta(grid.cell_volumes),
        )
        torch.testing.assert_close(default.data, explicit.data)

    def test_wall_distance_is_cast_to_the_field_dtype(self) -> None:
        grid = make_grid()
        distance = torch.full((grid.num_cells,), 0.25, dtype=torch.float32)
        out = require_distance(distance, _nu(grid))
        assert out.dtype == DTYPE
        torch.testing.assert_close(out, _full(grid, 0.25))

    def test_like_scalar_copies_the_value_into_the_shape(self) -> None:
        like = torch.zeros(2, 3, dtype=DTYPE)
        out = like_scalar(2.5, like)
        assert out.shape == like.shape
        assert out.dtype == like.dtype
        torch.testing.assert_close(out, torch.full_like(like, 2.5))

    def test_non_generalized_models_keep_the_stored_viscosity(self) -> None:
        grid = make_grid()
        nu = _nu(grid)
        velocity = CellField.zeros(grid, dimVelocity, (3,), name=FieldName("U"))
        assert molecular_viscosity(_model("kEpsilon"), nu, velocity, None) is nu

    def test_generalized_newtonian_rebuilds_the_viscosity(self) -> None:
        grid = make_grid()
        model = ADAPTER.validate_python(
            {
                "simulationType": "laminar",
                "model": "generalizedNewtonian",
                "viscosity": {
                    "type": "CrossPowerLaw",
                    "nu0": 0.4,
                    "nuInf": 0.02,
                    "m": 3.0,
                    "n": 1.5,
                },
            }
        )
        velocity = CellField.zeros(grid, dimVelocity, (3,), name=FieldName("U"))
        nu = molecular_viscosity(model, _nu(grid), velocity, _shear(grid, 2.0))
        expected = 0.02 + (0.4 - 0.02) / (1.0 + (3.0 * 2.0) ** 1.5)
        torch.testing.assert_close(nu.data, _full(grid, expected))

    @pytest.mark.gpu
    def test_viscosities_match_cuda(self) -> None:
        def run(grid: IGrid) -> Tensor:
            gradient = _diagonal(grid, (3.0, 2.0, 1.0)).to(grid.device)
            parts = [
                _viscosity(
                    _model(name, kind),
                    _nu(grid),
                    k=_k(grid, 1.0),
                    epsilon=_epsilon(grid, 2.0),
                    gradient=gradient,
                ).data
                for name, kind in (
                    ("realizableKE", "RAS"),
                    ("Smagorinsky", "LES"),
                    ("WALE", "LES"),
                    ("sigma", "LES"),
                )
            ]
            return torch.stack(parts)

        assert_matches_cuda(run, make_grid())
