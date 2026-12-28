"""Scheme tables, ``none`` entries and gradient-key lookup."""

from __future__ import annotations

import pytest

from gridfoam.meta.config.fvschemes import (
    FvSchemesConfig,
    SchemeLine,
    select_scheme,
)
from gridfoam.meta.config.scheme_lines import GradSelection, parse_grad
from gridfoam.meta.enums import DdtScheme, DivScheme, GradScheme


def _grad(name: str = "Gauss linear") -> GradSelection:
    return parse_grad(tuple(name.split()), "grad")


class TestErrorHandling:
    """Empty lines, ``none`` with arguments, and missing lookups."""

    @pytest.mark.parametrize("value", ["", {"tokens": []}])
    def test_rejects_empty_scheme_line(self, value: object) -> None:
        with pytest.raises(ValueError, match="scheme entry is empty"):
            SchemeLine.model_validate(value)

    @pytest.mark.parametrize(
        ("schemes", "message"),
        [
            ({"ddtSchemes": {"default": "none extra"}}, "none stands alone"),
            (
                {"interpolationSchemes": {"default": "harmonic"}},
                "only linear is implemented",
            ),
            (
                {"divSchemes": {"div(phi,U)": "Gauss linearUpwind grad(U)"}},
                r"no scheme for grad\(U\)",
            ),
        ],
        ids=[
            "none-with-arguments",
            "unsupported-interpolation",
            "missing-gradient",
        ],
    )
    def test_rejects_invalid_schemes(
        self, schemes: dict[str, dict[str, str]], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            FvSchemesConfig.model_validate(schemes)

    def test_select_without_entry_or_default_raises(self) -> None:
        with pytest.raises(ValueError, match="no scheme for U"):
            select_scheme({}, "U", "gradSchemes")

    def test_select_explicit_none_raises_despite_default(self) -> None:
        """An explicit ``none`` wins over a usable default."""
        table: dict[str, GradSelection | None] = {
            "U": None,
            "default": _grad(),
        }
        with pytest.raises(ValueError, match="selects none for U"):
            select_scheme(table, "U", "gradSchemes")

    def test_select_falls_back_to_none_default_and_raises(self) -> None:
        """A field without its own entry inherits a ``none`` default."""
        schemes = FvSchemesConfig.model_validate(
            {"ddtSchemes": {"default": "none", "T": "Euler"}}
        )
        with pytest.raises(ValueError, match="selects none for U"):
            select_scheme(schemes.parsed_ddt, "U", "ddtSchemes")


class TestNumerics:
    """Parsed tables and comma-normalized keys."""

    def test_scheme_line_splits_name_and_arguments(self) -> None:
        line = SchemeLine.model_validate("Gauss linear")
        assert line.name == "Gauss"
        assert line.arguments == ("linear",)
        assert str(line) == "Gauss linear"

    def test_select_explicit_entry_before_default(self) -> None:
        explicit = _grad("leastSquares")
        default = _grad("Gauss linear")
        table = {"U": explicit, "default": default}
        assert select_scheme(table, "U", "gradSchemes") is explicit
        assert select_scheme(table, "p", "gradSchemes") is default

    @pytest.mark.parametrize(
        "key",
        ["div(phi,U)", "div(phi , U)", "div(phi,  U)"],
    )
    def test_comma_keys_share_one_entry(self, key: str) -> None:
        schemes = FvSchemesConfig.model_validate(
            {
                "gradSchemes": {"grad(U)": "leastSquares"},
                "divSchemes": {key: "bounded Gauss linearUpwind grad(U)"},
            }
        )
        parsed = schemes.parsed_div["div(phi, U)"]
        assert parsed is not None
        assert parsed.scheme is DivScheme.GAUSS_LINEAR_UPWIND
        assert parsed.bounded is True
        assert parsed.grad_scheme is GradScheme.LEAST_SQUARES

    def test_none_default_parses_to_none_beside_named_entry(self) -> None:
        schemes = FvSchemesConfig.model_validate(
            {"ddtSchemes": {"default": "none", "T": "Euler"}}
        )
        assert schemes.parsed_ddt["default"] is None
        named = schemes.parsed_ddt["T"]
        assert named is not None
        assert named.scheme is DdtScheme.EULER
        selected = select_scheme(schemes.parsed_ddt, "T", "ddtSchemes")
        assert selected.scheme is DdtScheme.EULER

    def test_linear_interpolation_and_flux_required_are_kept(self) -> None:
        schemes = FvSchemesConfig.model_validate(
            {
                "interpolationSchemes": {"default": "linear"},
                "fluxRequired": {"p": True},
            }
        )
        assert schemes.parsed_interpolation["default"] == "linear"
        assert schemes.flux_required["p"] is True
