"""Finite-volume scheme selections keyed by field and operator names."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from functools import cached_property
from typing import override

from pydantic import BaseModel, Field, field_validator, model_validator

from gridfoam.meta.config.base import OpenFoamModel
from gridfoam.meta.config.scheme_lines import (
    DdtSelection,
    DivSelection,
    GradSelection,
    LaplacianSelection,
    SnGradSelection,
    parse_ddt,
    parse_div,
    parse_grad,
    parse_laplacian,
    parse_sn_grad,
)


# ---------------------------------------------------------------------------
# fvSchemes configuration
# ---------------------------------------------------------------------------
class SchemeLine(BaseModel, frozen=True):
    """Whitespace tokens of one ``fvSchemes`` scheme line."""

    tokens: tuple[str, ...]

    @model_validator(mode="before")
    @classmethod
    def _from_line(cls, value: object) -> object:
        if isinstance(value, str):
            return {"tokens": value.split()}
        return value

    @model_validator(mode="after")
    def _require_nonempty(self) -> SchemeLine:
        if not self.tokens:
            raise ValueError("scheme entry is empty")
        return self

    @property
    def name(self) -> str:
        """Runtime-selection name, the first token."""
        return self.tokens[0]

    @property
    def arguments(self) -> tuple[str, ...]:
        """Tokens that follow the runtime-selection name."""
        return self.tokens[1:]

    @override
    def __str__(self) -> str:
        return " ".join(self.tokens)


def _parse_table[T](
    table: Mapping[str, SchemeLine],
    dictionary: str,
    parse: Callable[[tuple[str, ...], str], T],
) -> dict[str, T | None]:
    """Keep parsed entries; None is an explicitly disabled default."""
    parsed: dict[str, T | None] = {}
    for key, line in table.items():
        if line.name == "none":
            if line.arguments:
                raise ValueError(f"{dictionary} {key}: none stands alone")
            parsed[key] = None
        else:
            parsed[key] = parse(line.tokens, f"{dictionary} {key}")
    return parsed


def select_scheme[T](
    table: Mapping[str, T | None], key: str, dictionary: str
) -> T:
    """Select an explicit entry or its default, without parsing it again.

    Parameters
    ----------
    table : mapping of str to T or None
        Parsed scheme entries, with ``None`` meaning ``none``.
    key : str
        Entry to select.
    dictionary : str
        Scheme dictionary named in error messages.

    Returns
    -------
    T
        The entry for ``key``, or the ``default`` entry.

    Raises
    ------
    ValueError
        No entry or default exists, or the selected entry is ``none``.
    """
    if key in table:
        selected = table[key]
    elif "default" in table:
        selected = table["default"]
    else:
        raise ValueError(f"{dictionary} has no scheme for {key}")
    if selected is None:
        raise ValueError(f"{dictionary} selects none for {key}")
    return selected


def _parse_interpolation(tokens: tuple[str, ...], where: str) -> str:
    if tokens != ("linear",):
        raise ValueError(
            f"{where}: only linear is implemented, got '{' '.join(tokens)}'"
        )
    return "linear"


class FvSchemesConfig(OpenFoamModel, frozen=True):
    """Validated ``fvSchemes`` tables keyed by operator or ``default``.

    Attributes
    ----------
    ddt_schemes : dict of str to SchemeLine
        Time derivatives (``ddtSchemes``).
    grad_schemes : dict of str to SchemeLine
        Cell gradients (``gradSchemes``).
    div_schemes : dict of str to SchemeLine
        Divergence and convection terms (``divSchemes``).
    laplacian_schemes : dict of str to SchemeLine
        Diffusion terms (``laplacianSchemes``).
    interpolation_schemes : dict of str to SchemeLine
        Cell-to-face interpolation (``interpolationSchemes``).
    sn_grad_schemes : dict of str to SchemeLine
        Face-normal gradients (``snGradSchemes``).
    flux_required : dict of str to bool
        Parsed ``fluxRequired`` flags by field. The current operators
        determine which fluxes to compute independently of these flags.
    """

    ddt_schemes: dict[str, SchemeLine] = Field(
        default_factory=dict, alias="ddtSchemes"
    )
    grad_schemes: dict[str, SchemeLine] = Field(
        default_factory=dict, alias="gradSchemes"
    )
    div_schemes: dict[str, SchemeLine] = Field(
        default_factory=dict, alias="divSchemes"
    )
    laplacian_schemes: dict[str, SchemeLine] = Field(
        default_factory=dict, alias="laplacianSchemes"
    )
    interpolation_schemes: dict[str, SchemeLine] = Field(
        default_factory=dict, alias="interpolationSchemes"
    )
    sn_grad_schemes: dict[str, SchemeLine] = Field(
        default_factory=dict, alias="snGradSchemes"
    )
    flux_required: dict[str, bool] = Field(
        default_factory=dict, alias="fluxRequired"
    )

    @field_validator(
        "ddt_schemes",
        "grad_schemes",
        "div_schemes",
        "laplacian_schemes",
        "interpolation_schemes",
        "sn_grad_schemes",
        mode="before",
    )
    @classmethod
    def _normalize_keys(cls, d: dict[str, object] | None) -> dict[str, object]:
        if d is None:
            return {}
        return {re.sub(r"\s*,\s*", ", ", k): v for k, v in d.items()}

    @cached_property
    def parsed_ddt(self) -> dict[str, DdtSelection | None]:
        """Parsed ``ddtSchemes``; ``None`` means an explicit ``none`` entry."""
        return _parse_table(self.ddt_schemes, "ddtSchemes", parse_ddt)

    @cached_property
    def parsed_grad(self) -> dict[str, GradSelection | None]:
        """Parsed ``gradSchemes``."""
        return _parse_table(self.grad_schemes, "gradSchemes", parse_grad)

    @cached_property
    def parsed_div(self) -> dict[str, DivSelection | None]:
        """Parsed ``divSchemes`` with resolved gradient references."""

        def resolve_grad(key: str) -> GradSelection:
            return select_scheme(self.parsed_grad, key, "gradSchemes")

        return _parse_table(
            self.div_schemes,
            "divSchemes",
            lambda tokens, where: parse_div(tokens, where, resolve_grad),
        )

    @cached_property
    def parsed_laplacian(self) -> dict[str, LaplacianSelection | None]:
        """Parsed ``laplacianSchemes``."""
        return _parse_table(
            self.laplacian_schemes, "laplacianSchemes", parse_laplacian
        )

    @cached_property
    def parsed_sn_grad(self) -> dict[str, SnGradSelection | None]:
        """Parsed ``snGradSchemes``."""
        return _parse_table(
            self.sn_grad_schemes, "snGradSchemes", parse_sn_grad
        )

    @cached_property
    def parsed_interpolation(self) -> dict[str, str | None]:
        """Parsed ``interpolationSchemes`` (only ``linear`` is implemented)."""
        return _parse_table(
            self.interpolation_schemes,
            "interpolationSchemes",
            _parse_interpolation,
        )

    @model_validator(mode="after")
    def _parse_schemes(self) -> FvSchemesConfig:
        # Force parsing at input, including named gradient references.
        # cached_property retains the results without changing YAML output.
        _ = (
            self.parsed_ddt,
            self.parsed_grad,
            self.parsed_div,
            self.parsed_laplacian,
            self.parsed_sn_grad,
            self.parsed_interpolation,
        )
        return self
