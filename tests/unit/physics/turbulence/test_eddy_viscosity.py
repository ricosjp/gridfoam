"""The LES ``nut`` formulas, the ``turbulence`` switch and wall distance.

Each RAS formula is tested next to its transport equation under
``ras/``; this file covers the formulas and helpers of
``eddy_viscosity.py`` only.
"""

from __future__ import annotations

import math

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config.property import (
    KEpsilonTurbulence,
    SigmaTurbulence,
    SmagorinskyTurbulence,
    TurbulenceConfig,
    WALETurbulence,
)
from gridfoam.meta.field_names import FieldName
from gridfoam.physics.turbulence.eddy_viscosity import (
    SigmaEddyViscosity,
    SmagorinskyEddyViscosity,
    WaleEddyViscosity,
    ZeroEddyViscosity,
    like_scalar,
    require_distance,
    turbulent_viscosity_field,
)
from gridfoam.physics.turbulence.interfaces import IEddyViscosity, NutInputs
from gridfoam.physics.turbulence.ras.k_epsilon import KEpsilonEddyViscosity
from gridfoam.utils.dimensions import (
    DimensionMismatchError,
    PhlowerDimensionTensor,
    dimless,
    dimViscosity,
)

DTYPE = torch.float64
NU = 1e-3
LES_MODELS = ["Smagorinsky", "WALE", "sigma"]
K_EPSILON = KEpsilonTurbulence.model_validate(
    {"simulationType": "RAS", "model": "kEpsilon"}
)
SMAGORINSKY = SmagorinskyTurbulence.model_validate(
    {"simulationType": "LES", "model": "Smagorinsky"}
)


def _les(model: str, **coefficients: object) -> IEddyViscosity:
    """LES formula of ``model`` with the given coefficients."""
    data = {"simulationType": "LES", "model": model, **coefficients}
    if model == "Smagorinsky":
        return SmagorinskyEddyViscosity(
            SmagorinskyTurbulence.model_validate(data)
        )
    if model == "WALE":
        return WaleEddyViscosity(WALETurbulence.model_validate(data))
    return SigmaEddyViscosity(SigmaTurbulence.model_validate(data))


def _nu(
    grid: IGrid, dimension: PhlowerDimensionTensor = dimViscosity
) -> CellField:
    return CellField.uniform(grid, NU, dimension, name=FieldName("nu"))


def _nut(
    eddy: IEddyViscosity,
    grid: IGrid,
    gradient: Tensor | None,
    delta: Tensor | None = None,
) -> Tensor:
    """``nut`` of ``eddy`` from a velocity gradient and filter width."""
    inputs = NutInputs(_nu(grid), {}, gradient=gradient, delta=delta)
    return eddy.evaluate(inputs)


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
    @pytest.mark.parametrize("model", LES_MODELS)
    def test_les_formula_without_velocity_gradient_is_rejected(
        self, model: str
    ) -> None:
        with pytest.raises(ValueError, match="requires grad"):
            _nut(_les(model), make_grid(), None)

    def test_dimensionless_molecular_viscosity_is_rejected(self) -> None:
        inputs = NutInputs(_nu(make_grid(), dimless), {})
        with pytest.raises(DimensionMismatchError, match="nu"):
            turbulent_viscosity_field(SMAGORINSKY, ZeroEddyViscosity(), inputs)

    def test_missing_wall_distance_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="requires the wall distance"):
            require_distance(None, _nu(make_grid()))

    @pytest.mark.parametrize("shape", [(3,), (17,), (16, 1), (1, 16)])
    @pytest.mark.untyped_input
    def test_wall_distance_of_the_wrong_shape_is_rejected(
        self, shape: tuple[int, ...]
    ) -> None:
        with pytest.raises(ValueError, match="wall distance shape"):
            require_distance(torch.ones(shape, dtype=DTYPE), _nu(make_grid()))


class TestNumerics:
    def test_enabled_closure_returns_its_formula_as_the_nut_field(
        self,
    ) -> None:
        grid = make_grid()
        eddy = SmagorinskyEddyViscosity(SMAGORINSKY)
        inputs = NutInputs(_nu(grid), {}, gradient=_shear(grid, 2.0))
        nut = turbulent_viscosity_field(SMAGORINSKY, eddy, inputs)
        torch.testing.assert_close(nut.data, eddy.evaluate(inputs))
        assert nut.name == "nut"
        assert nut.dimension == dimViscosity

    @pytest.mark.parametrize(
        ("config", "eddy"),
        [
            (K_EPSILON, KEpsilonEddyViscosity(K_EPSILON)),
            (SMAGORINSKY, SmagorinskyEddyViscosity(SMAGORINSKY)),
        ],
        ids=["RAS", "LES"],
    )
    def test_switched_off_closure_gives_zero_without_evaluating(
        self, config: TurbulenceConfig, eddy: IEddyViscosity
    ) -> None:
        """The inputs lack every field, so evaluating the formula raises."""
        grid = make_grid()
        off = config.model_copy(update={"turbulence": False})
        nut = turbulent_viscosity_field(off, eddy, NutInputs(_nu(grid), {}))
        torch.testing.assert_close(nut.data, _full(grid, 0.0))
        assert nut.dimension == dimViscosity

    def test_laminar_formula_gives_zero_viscosity(self) -> None:
        grid = make_grid()
        nut = ZeroEddyViscosity().evaluate(NutInputs(_nu(grid), {}))
        torch.testing.assert_close(nut, _full(grid, 0.0))

    @pytest.mark.parametrize("model", LES_MODELS)
    def test_les_viscosity_vanishes_for_a_zero_gradient(
        self, model: str
    ) -> None:
        grid = make_grid()
        nut = _nut(
            _les(model), grid, torch.zeros(grid.num_cells, 3, 3, dtype=DTYPE)
        )
        torch.testing.assert_close(nut, _full(grid, 0.0), atol=1e-12, rtol=0)

    @pytest.mark.parametrize("rate", [1.0, 4.0])
    def test_smagorinsky_in_simple_shear(self, rate: float) -> None:
        # k balances production and dissipation: nut = Ck^1.5 d^2 rate/sqrt(Ce).
        grid = make_grid()
        eddy = SmagorinskyEddyViscosity(SMAGORINSKY)
        nut = _nut(eddy, grid, _shear(grid, rate))
        delta = grid.cell_volumes ** (1.0 / 3.0)
        ck, ce = SMAGORINSKY.ck, SMAGORINSKY.ce
        expected = ck**1.5 * delta**2 * rate / math.sqrt(ce)
        torch.testing.assert_close(nut, expected, rtol=1e-9, atol=0)

    def test_smagorinsky_scales_with_the_square_of_the_filter(self) -> None:
        grid = make_grid()
        gradient = _shear(grid, 2.0)
        eddy = _les("Smagorinsky")
        one = _nut(eddy, grid, gradient, _full(grid, 1.0))
        three = _nut(eddy, grid, gradient, _full(grid, 3.0))
        torch.testing.assert_close(three, 9.0 * one)

    def test_wale_vanishes_in_pure_shear(self) -> None:
        # The wall-adapting operator sd is zero for simple shear.
        grid = make_grid()
        nut = _nut(_les("WALE"), grid, _shear(grid, 3.0))
        torch.testing.assert_close(nut, _full(grid, 0.0), atol=1e-12, rtol=0)

    def test_wale_is_positive_for_a_three_dimensional_strain(self) -> None:
        grid = make_grid()
        nut = _nut(_les("WALE"), grid, _diagonal(grid, (3.0, -1.0, -2.0)))
        assert torch.all(nut > 0.0)

    def test_wale_is_linear_in_the_gradient_and_quadratic_in_the_filter(
        self,
    ) -> None:
        grid = make_grid()
        eddy = _les("WALE")
        gradient = _diagonal(grid, (30.0, -10.0, -20.0))
        base = _nut(eddy, grid, gradient, _full(grid, 0.1))
        doubled = _nut(eddy, grid, 2.0 * gradient, _full(grid, 0.1))
        wider = _nut(eddy, grid, gradient, _full(grid, 0.2))
        torch.testing.assert_close(doubled, 2.0 * base, rtol=1e-6, atol=0)
        torch.testing.assert_close(wider, 4.0 * base, rtol=1e-6, atol=0)

    def test_sigma_vanishes_for_two_dimensional_flow(self) -> None:
        grid = make_grid()
        nut = _nut(_les("sigma"), grid, _shear(grid, 3.0))
        torch.testing.assert_close(nut, _full(grid, 0.0), atol=1e-6, rtol=0)

    def test_sigma_of_a_three_dimensional_strain(self) -> None:
        # Singular values (3, 2, 1): sigma3 (s1 - s2)(s2 - s3) / s1^2 = 1 / 9.
        grid = make_grid()
        nut = _nut(
            _les("sigma", Csigma=1.5),
            grid,
            _diagonal(grid, (3.0, 2.0, 1.0)),
            _full(grid, 0.2),
        )
        torch.testing.assert_close(
            nut, _full(grid, 0.2**2 * 1.5 / 9.0), rtol=1e-6, atol=0
        )

    def test_wall_distance_is_cast_to_the_field_dtype(self) -> None:
        grid = make_grid()
        distance = torch.full((grid.num_cells,), 0.25, dtype=torch.float32)
        out = require_distance(distance, _nu(grid))
        assert out.dtype == DTYPE
        torch.testing.assert_close(out, _full(grid, 0.25))

    def test_like_scalar_fills_the_shape_and_dtype_of_its_template(
        self,
    ) -> None:
        like = torch.zeros(2, 3, dtype=DTYPE)
        out = like_scalar(2.5, like)
        assert out.shape == like.shape
        assert out.dtype == like.dtype
        torch.testing.assert_close(out, torch.full_like(like, 2.5))

    @pytest.mark.gpu
    def test_les_viscosities_match_cuda(self) -> None:
        def run(grid: IGrid) -> Tensor:
            gradient = _diagonal(grid, (3.0, 2.0, 1.0)).to(grid.device)
            return torch.stack(
                [_nut(_les(name), grid, gradient) for name in LES_MODELS]
            )

        assert_matches_cuda(run, make_grid())
