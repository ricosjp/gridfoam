"""``fvSchemes`` lookup and the operators selected by those entries."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.fields import interior_mask, linear_scalar_field
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.operators.laplacian import laplacian
from gridfoam.meta.config.fvschemes import FvSchemesConfig
from gridfoam.meta.enums import (
    DdtScheme,
    DivScheme,
    GradScheme,
    LaplacianScheme,
    SnGradScheme,
)
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless


def _config() -> FvSchemesConfig:
    return FvSchemesConfig.model_validate(
        {
            "ddtSchemes": {"default": "steadyState", "ddt(T)": "Euler"},
            "gradSchemes": {
                "default": "Gauss linear",
                "grad(U)": "leastSquares",
            },
            "divSchemes": {
                "default": "Gauss linear",
                "div(phi, T)": "Gauss upwind",
            },
            "laplacianSchemes": {
                "default": "Gauss linear orthogonal",
                "laplacian(T)": "Gauss linear corrected",
            },
            "snGradSchemes": {
                "default": "orthogonal",
                "snGrad(T)": "corrected",
            },
            "interpolationSchemes": {"default": "linear"},
        }
    )


def _least_squares_gradient(grid: AxisProjectedGrid) -> Tensor:
    schemes = FvSchemesConfig.model_validate(
        {"gradSchemes": {"default": "leastSquares"}}
    )
    field = linear_scalar_field(grid).with_name(field_name("T"))
    return FvDiscretization(schemes).fvc.grad(field)[interior_mask(grid)]


class TestErrorHandling:
    """Missing, disabled and unnamed scheme lookups."""

    def test_missing_default_is_rejected(self) -> None:
        discretization = FvDiscretization(FvSchemesConfig.model_validate({}))
        with pytest.raises(ValueError, match="no scheme"):
            discretization.ddt_scheme("T")

    def test_none_is_rejected(self) -> None:
        schemes = FvSchemesConfig.model_validate(
            {"gradSchemes": {"default": "none"}}
        )
        with pytest.raises(ValueError, match="none"):
            FvDiscretization(schemes).grad_scheme("grad(T)")

    def test_unnamed_field_is_rejected(self) -> None:
        grid = make_grid()
        field = CellField.zeros(grid, dimless)
        discretization = FvDiscretization(_config())
        with pytest.raises(ValueError, match="field name"):
            discretization.fvc.grad(field)

    def test_div_argument_kinds(self) -> None:
        grid = make_grid()
        discretization = FvDiscretization(_config())
        face = FaceField.zeros(grid, dimless, name=field_name("phi"))
        cell = CellField.zeros(grid, dimless, name=field_name("T"))
        with pytest.raises(TypeError, match="cell field"):
            discretization.fvc.div(face)
        with pytest.raises(TypeError, match="face flux"):
            discretization.fvc.div(cell, cell)


class TestNumerics:
    """Explicit entries override ``default``; least squares is exact."""

    @pytest.mark.parametrize(
        ("reader", "key", "expected"),
        [
            ("ddt_scheme", "T", DdtScheme.EULER),
            ("ddt_scheme", "U", DdtScheme.STEADY_STATE),
            ("grad_scheme", "grad(U)", GradScheme.LEAST_SQUARES),
            ("grad_scheme", "grad(p)", GradScheme.GAUSS_LINEAR),
            ("div_scheme", ("phi", "T"), DivScheme.GAUSS_UPWIND),
            ("div_scheme", ("U",), DivScheme.GAUSS_LINEAR),
            (
                "laplacian_scheme",
                ("T",),
                LaplacianScheme.GAUSS_LINEAR_CORRECTED,
            ),
            (
                "laplacian_scheme",
                ("nu", "U"),
                LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL,
            ),
            ("sn_grad_scheme", "T", SnGradScheme.CORRECTED),
            ("sn_grad_scheme", "p", SnGradScheme.ORTHOGONAL),
        ],
    )
    def test_named_entry_overrides_default(
        self, reader: str, key: str | tuple[str, ...], expected: object
    ) -> None:
        discretization = FvDiscretization(_config())
        method = getattr(discretization, reader)
        args = (key,) if isinstance(key, str) else key
        assert method(*args).scheme is expected

    def test_numeric_diffusivity_selects_the_unknown_only_entry(
        self,
    ) -> None:
        # Only laplacian(T) is usable, so any other key raises. A number
        # must keep that key after it is promoted to a field.
        schemes = FvSchemesConfig.model_validate(
            {
                "laplacianSchemes": {
                    "default": "none",
                    "laplacian(T)": "Gauss linear corrected",
                }
            }
        )
        grid = make_grid((4, 4, 1))
        field = linear_scalar_field(grid).with_name(field_name("T"))
        matrix = FvDiscretization(schemes).fvm.laplacian(2.0, field)
        expected = laplacian(2.0, field, LaplacianScheme.GAUSS_LINEAR_CORRECTED)
        torch.testing.assert_close(matrix.D(), expected.D())
        torch.testing.assert_close(matrix.source, expected.source)

    def test_linear_interpolation_is_accepted(self) -> None:
        assert FvDiscretization(_config()).interpolation_scheme("T") is None

    def test_least_squares_gradient_of_x(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        gradient = _least_squares_gradient(cartesian_grid)
        expected = torch.zeros_like(gradient)
        expected[:, 0] = 1.0
        torch.testing.assert_close(gradient, expected)

    def test_steady_ddt_is_a_zero_operator(self) -> None:
        grid = make_grid()
        field = linear_scalar_field(grid).with_name(field_name("U"))
        matrix = FvDiscretization(_config()).fvm.ddt(field, None)
        torch.testing.assert_close(matrix.diag, torch.zeros_like(matrix.diag))
        torch.testing.assert_close(
            matrix.source, torch.zeros_like(matrix.source)
        )

    @pytest.mark.gpu
    def test_least_squares_gradient_matches_cuda(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        assert_matches_cuda(_least_squares_gradient, cartesian_grid)
