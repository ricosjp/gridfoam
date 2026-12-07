"""Parsed ``fvSchemes`` lines and the coefficients they reject."""

from __future__ import annotations

import pytest

from gridfoam.meta.config.scheme_lines import (
    GradSelection,
    parse_ddt,
    parse_div,
    parse_grad,
    parse_laplacian,
    parse_sn_grad,
    try_parse_grad,
)
from gridfoam.meta.enums import (
    DdtScheme,
    DivScheme,
    GradScheme,
    LaplacianScheme,
    SnGradScheme,
)


class TestErrorHandling:
    """Unknown names, extra tokens and coefficients outside ``[0, 1]``."""

    def test_rejects_empty_line(self) -> None:
        with pytest.raises(ValueError, match="scheme entry is empty"):
            parse_ddt((), "ddtSchemes default")

    @pytest.mark.parametrize(
        ("tokens", "match"),
        [
            (("CrankNicolson",), "requires a coefficient"),
            (("CrankNicolson", "1.5"), "in \\[0, 1\\]"),
            (("CrankNicolson", "abc"), "must be a number"),
            (("Euler", "0.5"), "stands alone"),
            (("noSuchScheme",), "unknown scheme"),
        ],
    )
    def test_rejects_invalid_ddt_line(
        self, tokens: tuple[str, ...], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            parse_ddt(tokens, "ddtSchemes default")

    def test_cell_limited_coefficient_outside_unit_interval_raises(
        self,
    ) -> None:
        """A recognized limiter with a bad coefficient is not 'unknown'."""
        with pytest.raises(ValueError, match="in \\[0, 1\\]"):
            parse_grad(("cellLimited", "Gauss", "linear", "1.5"), "grad")

    def test_rejects_cell_limited_with_extra_coefficient(self) -> None:
        with pytest.raises(ValueError, match="unknown gradient scheme"):
            parse_grad(
                ("cellLimited", "Gauss", "linear", "0.5", "0.25"), "grad"
            )

    @pytest.mark.parametrize(
        ("tokens", "match"),
        [
            (("bounded",), "bounded needs a Gauss scheme"),
            (("Gauss", "LUST"), "needs a gradient scheme"),
            (("Gauss", "upwind", "0.5"), "unexpected"),
            (("Gauss", "limitedLinear", "0.2", "0.3"), "one coefficient"),
            (("not a scheme",), "unknown scheme"),
        ],
    )
    def test_rejects_invalid_div_line(
        self, tokens: tuple[str, ...], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            parse_div(tokens, "divSchemes default")

    def test_rejects_unreadable_inline_div_gradient(self) -> None:
        with pytest.raises(ValueError, match="cannot read gradient scheme"):
            parse_div(("Gauss", "linearUpwind", "foo", "bar"), "div")

    @pytest.mark.parametrize(
        ("tokens", "match"),
        [
            (("linear", "orthogonal"), "expected Gauss"),
            (("Gauss", "cubic", "orthogonal"), "unknown interpolation"),
            (("Gauss", "linear", "limited", "1.5"), "in \\[0, 1\\]"),
        ],
    )
    def test_rejects_invalid_laplacian_line(
        self, tokens: tuple[str, ...], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            parse_laplacian(tokens, "laplacianSchemes default")

    @pytest.mark.parametrize(
        ("tokens", "match"),
        [
            (("orthogonal", "0.5"), "stands alone"),
            (("faceCorrected",), "unknown scheme"),
            (("limited", "0.2", "0.3"), "one coefficient"),
        ],
    )
    def test_rejects_invalid_sn_grad_line(
        self, tokens: tuple[str, ...], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            parse_sn_grad(tokens, "snGradSchemes default")


class TestNumerics:
    """Scheme names and coefficients read from a line."""

    @pytest.mark.parametrize(
        "name", ["Euler", "backward", "steadyState", "localEuler"]
    )
    def test_standalone_ddt_has_unit_off_center_coefficient(
        self, name: str
    ) -> None:
        parsed = parse_ddt((name,), "ddt")
        assert parsed.scheme is DdtScheme(name)
        assert parsed.oc_coeff == pytest.approx(1.0)

    @pytest.mark.parametrize(
        ("token", "coeff"),
        [("0", 0.0), ("0.25", 0.25), ("1", 1.0)],
    )
    def test_crank_nicolson_coefficient_is_inclusive(
        self, token: str, coeff: float
    ) -> None:
        parsed = parse_ddt(("CrankNicolson", token), "ddt")
        assert parsed.scheme is DdtScheme.CRANK_NICOLSON
        assert parsed.oc_coeff == pytest.approx(coeff)

    @pytest.mark.parametrize(
        ("tokens", "scheme", "coeff", "base"),
        [
            (
                ("Gauss", "linear"),
                GradScheme.GAUSS_LINEAR,
                1.0,
                GradScheme.GAUSS_LINEAR,
            ),
            (
                ("leastSquares",),
                GradScheme.LEAST_SQUARES,
                1.0,
                GradScheme.GAUSS_LINEAR,
            ),
            (
                ("cellLimited", "Gauss", "linear", "0.25"),
                GradScheme.CELL_LIMITED,
                0.25,
                GradScheme.GAUSS_LINEAR,
            ),
            (
                ("cellLimited", "leastSquares", "0"),
                GradScheme.CELL_LIMITED,
                0.0,
                GradScheme.LEAST_SQUARES,
            ),
            (
                ("cellLimited", "Gauss", "linear"),
                GradScheme.CELL_LIMITED,
                1.0,
                GradScheme.GAUSS_LINEAR,
            ),
        ],
    )
    def test_grad_scheme_coefficient_and_base(
        self,
        tokens: tuple[str, ...],
        scheme: GradScheme,
        coeff: float,
        base: GradScheme,
    ) -> None:
        parsed = parse_grad(tokens, "grad")
        assert parsed.scheme is scheme
        assert parsed.coeff == pytest.approx(coeff)
        assert parsed.base is base

    def test_grad_key_is_not_an_inline_scheme(self) -> None:
        """``grad(U)`` is a table key, so the inline reader returns none."""
        assert try_parse_grad(("grad(U)",), "div") is None
        assert try_parse_grad((), "div") is None

    def test_limited_linear_v_is_not_read_as_limited_linear(self) -> None:
        parsed = parse_div(("Gauss", "limitedLinearV", "0.25"), "div")
        assert parsed.scheme is DivScheme.GAUSS_LIMITED_LINEAR_V
        assert parsed.coeff == pytest.approx(0.25)
        assert parsed.bounded is False

    def test_bounded_prefix_sets_bounded_flag(self) -> None:
        parsed = parse_div(("bounded", "Gauss", "upwind"), "div")
        assert parsed.scheme is DivScheme.GAUSS_UPWIND
        assert parsed.bounded is True

    def test_inline_gradient_scheme_is_parsed(self) -> None:
        parsed = parse_div(("Gauss", "linearUpwind", "leastSquares"), "div")
        assert parsed.scheme is DivScheme.GAUSS_LINEAR_UPWIND
        assert parsed.grad_scheme is GradScheme.LEAST_SQUARES

    def test_gradient_key_is_resolved_when_requested(self) -> None:
        def resolve(key: str) -> GradSelection:
            assert key == "grad(U)"
            return parse_grad(("cellLimited", "Gauss", "linear", "0.5"), key)

        parsed = parse_div(("Gauss", "LUST", "grad(U)"), "div", resolve)
        assert parsed.scheme is DivScheme.GAUSS_LUST
        assert parsed.grad_scheme is GradScheme.CELL_LIMITED
        assert parsed.grad_coeff == pytest.approx(0.5)
        assert parsed.grad_base is GradScheme.GAUSS_LINEAR

    def test_unresolved_gradient_key_keeps_the_convection_scheme(self) -> None:
        parsed = parse_div(("Gauss", "linearUpwind", "grad(U)"), "div")
        assert parsed.scheme is DivScheme.GAUSS_LINEAR_UPWIND
        assert parsed.bounded is False

    @pytest.mark.parametrize(
        ("tokens", "scheme", "coeff"),
        [
            (
                ("Gauss", "linear", "orthogonal"),
                LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL,
                0.5,
            ),
            (
                ("Gauss", "harmonic", "corrected"),
                LaplacianScheme.GAUSS_HARMONIC_CORRECTED,
                0.5,
            ),
            (
                ("Gauss", "linear", "limited", "0.25"),
                LaplacianScheme.GAUSS_LINEAR_LIMITED,
                0.25,
            ),
            (
                ("Gauss", "harmonic", "limited", "corrected", "0.75"),
                LaplacianScheme.GAUSS_HARMONIC_LIMITED,
                0.75,
            ),
        ],
    )
    def test_laplacian_scheme_and_correction_coefficient(
        self,
        tokens: tuple[str, ...],
        scheme: LaplacianScheme,
        coeff: float,
    ) -> None:
        parsed = parse_laplacian(tokens, "laplacian")
        assert parsed.scheme is scheme
        assert parsed.coeff == pytest.approx(coeff)

    @pytest.mark.parametrize(
        ("tokens", "coeff"),
        [
            (("orthogonal",), 0.5),
            (("uncorrected",), 0.5),
            (("corrected",), 0.5),
            (("limited",), 0.5),
            (("limited", "0.25"), 0.25),
            (("limited", "corrected", "0.25"), 0.25),
            (("limited", "corrected"), 0.5),
        ],
    )
    def test_sn_grad_coefficient_is_explicit_or_half(
        self, tokens: tuple[str, ...], coeff: float
    ) -> None:
        parsed = parse_sn_grad(tokens, "snGrad")
        assert parsed.scheme is SnGradScheme(tokens[0])
        assert parsed.coeff == pytest.approx(coeff)
