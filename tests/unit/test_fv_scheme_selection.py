"""``select_scheme`` reads a parsed ``fvSchemes`` table.

Lookup order is the field key, then ``default``, then ``ValueError``.
An explicit ``none`` entry also raises. Scheme lines are OpenFOAM
strings such as ``Gauss linear``, ``Gauss linear corrected`` and
``Euler``.
"""

from __future__ import annotations

import pytest

from gridfoam.meta.config.fvschemes import FvSchemesConfig, select_scheme
from gridfoam.meta.enums import (
    DdtScheme,
    DivScheme,
    GradScheme,
    LaplacianScheme,
    SnGradScheme,
)

type SchemeName = (
    DdtScheme | GradScheme | DivScheme | LaplacianScheme | SnGradScheme
)


def test_lookup_order_is_field_key_then_default_then_error() -> None:
    """A field key wins, a missing key uses ``default``, and neither fails."""
    configured = FvSchemesConfig.model_validate(
        {
            "laplacianSchemes": {
                "default": "Gauss linear corrected",
                "laplacian(q)": "Gauss linear uncorrected",
            }
        }
    )
    field = select_scheme(
        configured.parsed_laplacian, "laplacian(q)", "laplacianSchemes"
    )
    default = select_scheme(
        configured.parsed_laplacian, "laplacian(other)", "laplacianSchemes"
    )
    assert field.scheme is LaplacianScheme.GAUSS_LINEAR_UNCORRECTED
    assert default.scheme is LaplacianScheme.GAUSS_LINEAR_CORRECTED

    with pytest.raises(ValueError, match="no scheme"):
        select_scheme(
            FvSchemesConfig().parsed_laplacian,
            "laplacian(q)",
            "laplacianSchemes",
        )


def test_explicit_none_raises() -> None:
    """``none`` is a disabled entry, whether it is the key or the default."""
    disabled_default = FvSchemesConfig.model_validate(
        {"ddtSchemes": {"default": "none"}}
    )
    with pytest.raises(ValueError, match="none"):
        select_scheme(disabled_default.parsed_ddt, "ddt(q)", "ddtSchemes")

    disabled_key = FvSchemesConfig.model_validate(
        {
            "gradSchemes": {
                "default": "Gauss linear",
                "grad(q)": "none",
            }
        }
    )
    with pytest.raises(ValueError, match="none"):
        select_scheme(disabled_key.parsed_grad, "grad(q)", "gradSchemes")


@pytest.mark.parametrize(
    (
        "family",
        "parsed",
        "key",
        "default_line",
        "field_line",
        "default_scheme",
        "field_scheme",
    ),
    [
        (
            "ddtSchemes",
            "parsed_ddt",
            "ddt(q)",
            "Euler",
            "backward",
            DdtScheme.EULER,
            DdtScheme.BACKWARD,
        ),
        (
            "gradSchemes",
            "parsed_grad",
            "grad(q)",
            "Gauss linear",
            "leastSquares",
            GradScheme.GAUSS_LINEAR,
            GradScheme.LEAST_SQUARES,
        ),
        (
            "divSchemes",
            "parsed_div",
            "div(phi, q)",
            "Gauss linear",
            "Gauss upwind",
            DivScheme.GAUSS_LINEAR,
            DivScheme.GAUSS_UPWIND,
        ),
        (
            "laplacianSchemes",
            "parsed_laplacian",
            "laplacian(q)",
            "Gauss linear corrected",
            "Gauss linear uncorrected",
            LaplacianScheme.GAUSS_LINEAR_CORRECTED,
            LaplacianScheme.GAUSS_LINEAR_UNCORRECTED,
        ),
        (
            "snGradSchemes",
            "parsed_sn_grad",
            "snGrad(q)",
            "corrected",
            "uncorrected",
            SnGradScheme.CORRECTED,
            SnGradScheme.UNCORRECTED,
        ),
    ],
)
@pytest.mark.parametrize(
    "use_field_key",
    [False, True],
    ids=["default", "field-key"],
)
def test_each_family_prefers_its_field_key(
    family: str,
    parsed: str,
    key: str,
    default_line: str,
    field_line: str,
    default_scheme: SchemeName,
    field_scheme: SchemeName,
    use_field_key: bool,
) -> None:
    """Each parsed table prefers its own key and otherwise reads ``default``."""
    entries = (
        {"default": default_line, key: field_line}
        if use_field_key
        else {"default": field_line}
    )
    config = FvSchemesConfig.model_validate({family: entries})
    table = getattr(config, parsed)
    selected = select_scheme(table, key, family)
    assert selected.scheme is field_scheme
    if use_field_key:
        fallback = select_scheme(table, "unused(q)", family)
        assert fallback.scheme is default_scheme
