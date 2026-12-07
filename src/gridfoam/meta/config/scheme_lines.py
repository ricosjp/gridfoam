"""Parse one ``fvSchemes`` line into a typed selection.

This is the single reader of scheme lines.  ``FvSchemesConfig``
calls it while the case loads and retains the selections.
``gridfoam.fv.discretization.FvDiscretization`` only looks those
selections up.
The module depends only on the enums so the configuration layer can import it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from gridfoam.meta.enums import (
    DdtScheme,
    DivScheme,
    GradScheme,
    LaplacianScheme,
    SnGradScheme,
)

type Tokens = tuple[str, ...]
type GradResolver = Callable[[str], "GradSelection"]


# ---------------------------------------------------------------------------
# Selections
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DdtSelection:
    """Parsed ``ddtSchemes`` line."""

    scheme: DdtScheme
    oc_coeff: float = 1.0


@dataclass(frozen=True)
class GradSelection:
    """Parsed ``gradSchemes`` line."""

    scheme: GradScheme
    coeff: float = 1.0
    base: GradScheme = GradScheme.GAUSS_LINEAR


@dataclass(frozen=True)
class DivSelection:
    """Parsed ``divSchemes`` line, including its gradient scheme."""

    scheme: DivScheme
    coeff: float = 1.0
    grad_scheme: GradScheme = GradScheme.GAUSS_LINEAR
    grad_coeff: float = 1.0
    grad_base: GradScheme = GradScheme.GAUSS_LINEAR
    bounded: bool = False


@dataclass(frozen=True)
class LaplacianSelection:
    """Parsed ``laplacianSchemes`` line."""

    scheme: LaplacianScheme
    coeff: float = 0.5


@dataclass(frozen=True)
class SnGradSelection:
    """Parsed ``snGradSchemes`` line."""

    scheme: SnGradScheme
    coeff: float = 0.5


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------
def parse_ddt(tokens: Tokens, where: str) -> DdtSelection:
    """Read a ``ddtSchemes`` line.

    Parameters
    ----------
    tokens : tuple of str
        Words of the line.
    where : str
        Dictionary and key named in error messages.

    Raises
    ------
    ValueError
        The scheme name is unknown, or a coefficient is not in ``[0, 1]``.
    """
    name, arguments = _split(tokens, where)
    try:
        scheme = DdtScheme(name)
    except ValueError:
        raise _unknown(where, name, (m.value for m in DdtScheme)) from None
    if scheme is DdtScheme.CRANK_NICOLSON:
        if len(arguments) != 1:
            raise ValueError(
                f"{where}: CrankNicolson requires a coefficient in [0, 1]"
            )
        return DdtSelection(scheme, _unit_coeff(arguments[0], where))
    if arguments:
        raise ValueError(f"{where}: {scheme.value} stands alone")
    return DdtSelection(scheme)


def parse_grad(tokens: Tokens, where: str) -> GradSelection:
    """Read a ``gradSchemes`` line.

    Parameters
    ----------
    tokens : tuple of str
        Words of the line.
    where : str
        Dictionary and key named in error messages.

    Raises
    ------
    ValueError
        ``tokens`` is not a gradient scheme.
    """
    parsed = try_parse_grad(tokens, where)
    if parsed is None:
        shown = " ".join(tokens)
        raise ValueError(
            f"{where}: unknown gradient scheme '{shown}'; expected "
            + "Gauss linear, leastSquares or cellLimited <scheme> <coeff>"
        )
    return parsed


def try_parse_grad(tokens: Tokens, where: str) -> GradSelection | None:
    """Return the gradient selection, or ``None`` when ``tokens`` is not one.

    A ``None`` lets a ``divSchemes`` line name a ``gradSchemes`` key such
    as ``grad(U)`` instead of an inline scheme.  A recognized scheme with
    a bad coefficient raises ``ValueError``.

    Parameters
    ----------
    tokens : tuple of str
        Words of the line.
    where : str
        Dictionary and key named in error messages.

    Returns
    -------
    GradSelection or None
        The gradient selection, or ``None`` when ``tokens`` is not one.

    Raises
    ------
    ValueError
        A recognized scheme has a bad coefficient.
    """
    if not tokens:
        return None
    name, args = tokens[0], tokens[1:]
    if name == "Gauss" and args == ("linear",):
        return GradSelection(GradScheme.GAUSS_LINEAR)
    if name == "leastSquares" and not args:
        return GradSelection(GradScheme.LEAST_SQUARES)
    if name != "cellLimited":
        return None
    if args[:2] == ("Gauss", "linear"):
        base = GradScheme.GAUSS_LINEAR
        coeff_tokens = args[2:]
    elif args[:1] == ("leastSquares",):
        base = GradScheme.LEAST_SQUARES
        coeff_tokens = args[1:]
    else:
        return None
    if len(coeff_tokens) > 1:
        return None
    coeff = 1.0 if not coeff_tokens else _unit_coeff(coeff_tokens[0], where)
    return GradSelection(GradScheme.CELL_LIMITED, coeff, base)


def parse_div(
    tokens: Tokens, where: str, resolve_grad: GradResolver | None = None
) -> DivSelection:
    """Read a ``divSchemes`` line.

    Parameters
    ----------
    tokens : tuple of str
        Words of the line, with an optional leading ``bounded``.
    where : str
        Dictionary and key named in error messages.
    resolve_grad : callable, optional
        Looks up a ``gradSchemes`` key written after ``linearUpwind`` or
        ``LUST``.  Without it the key is accepted unresolved, which is
        what configuration validation needs.

    Raises
    ------
    ValueError
        The scheme name is unknown, a required gradient is missing, or
        a coefficient is not in ``[0, 1]``.
    """
    _split(tokens, where)
    bounded = tokens[0] == "bounded"
    if bounded:
        tokens = tokens[1:]
        if not tokens:
            raise ValueError(f"{where}: bounded needs a Gauss scheme")
    scheme, rest = _match_div(tokens, where)
    if scheme.takes_coeff():
        coeff = _optional_coeff(rest, where, default=1.0)
        return DivSelection(scheme, coeff, bounded=bounded)
    if scheme.needs_grad():
        if not rest:
            raise ValueError(f"{where}: {scheme.value} needs a gradient scheme")
        gradient = _gradient(rest, where, resolve_grad)
        if gradient is None:
            return DivSelection(scheme, bounded=bounded)
        return DivSelection(
            scheme,
            grad_scheme=gradient.scheme,
            grad_coeff=gradient.coeff,
            grad_base=gradient.base,
            bounded=bounded,
        )
    if rest:
        raise ValueError(
            f"{where}: unexpected '{' '.join(rest)}' after {scheme.value}"
        )
    return DivSelection(scheme, bounded=bounded)


def parse_laplacian(tokens: Tokens, where: str) -> LaplacianSelection:
    """Read a ``laplacianSchemes`` line ``Gauss <interp> <snGrad> [coeff]``.

    Parameters
    ----------
    tokens : tuple of str
        Words of the line.
    where : str
        Dictionary and key named in error messages.

    Raises
    ------
    ValueError
        The line is not ``Gauss <linear|harmonic> <snGrad>``, or the
        normal-gradient coefficient is not in ``[0, 1]``.
    """
    _split(tokens, where)
    if len(tokens) < 3 or tokens[0] != "Gauss":
        raise ValueError(f"{where}: expected Gauss <linear|harmonic> <snGrad>")
    interp = tokens[1]
    if interp not in {"linear", "harmonic"}:
        raise ValueError(f"{where}: unknown interpolation '{interp}'")
    normal = parse_sn_grad(tokens[2:], where)
    name = f"Gauss {interp} {normal.scheme.value}"
    return LaplacianSelection(LaplacianScheme(name), normal.coeff)


def parse_sn_grad(tokens: Tokens, where: str) -> SnGradSelection:
    """Read a ``snGradSchemes`` line.

    Parameters
    ----------
    tokens : tuple of str
        Words of the line.
    where : str
        Dictionary and key named in error messages.

    Raises
    ------
    ValueError
        The scheme name is unknown, or a coefficient is not in ``[0, 1]``.
    """
    name, arguments = _split(tokens, where)
    try:
        scheme = SnGradScheme(name)
    except ValueError:
        raise _unknown(where, name, (m.value for m in SnGradScheme)) from None
    if scheme is not SnGradScheme.LIMITED:
        if arguments:
            raise ValueError(f"{where}: {name} stands alone")
        return SnGradSelection(scheme)
    # ``limited corrected 0.5`` and ``limited 0.5`` are both OpenFOAM forms.
    numbers = tuple(token for token in arguments if token != "corrected")
    return SnGradSelection(scheme, _optional_coeff(numbers, where, default=0.5))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _split(tokens: Tokens, where: str) -> tuple[str, Tokens]:
    if not tokens:
        raise ValueError(f"{where}: scheme entry is empty")
    return tokens[0], tokens[1:]


def _unknown(where: str, name: str, allowed: Iterable[str]) -> ValueError:
    names = sorted(allowed)
    return ValueError(
        f"{where}: unknown scheme {name!r}; expected " + ", ".join(names)
    )


def _match_div(tokens: Tokens, where: str) -> tuple[DivScheme, Tokens]:
    """Longest ``DivScheme`` value that prefixes ``tokens``.

    Raises
    ------
    ValueError
        No scheme name prefixes ``tokens``.
    """
    text = " ".join(tokens)
    found: tuple[DivScheme, Tokens] | None = None
    for scheme in DivScheme:
        value = scheme.value
        if text == value:
            return scheme, ()
        prefix = value + " "
        if not text.startswith(prefix):
            continue
        if found is None or len(value) > len(found[0].value):
            found = (scheme, tuple(text[len(prefix) :].split()))
    if found is None:
        raise _unknown(where, text, (m.value for m in DivScheme))
    return found


def _gradient(
    tokens: Tokens, where: str, resolve_grad: GradResolver | None
) -> GradSelection | None:
    parsed = try_parse_grad(tokens, where)
    if parsed is not None:
        return parsed
    if len(tokens) == 1:
        return None if resolve_grad is None else resolve_grad(tokens[0])
    raise ValueError(
        f"{where}: cannot read gradient scheme '{' '.join(tokens)}'"
    )


def _optional_coeff(tokens: Tokens, where: str, *, default: float) -> float:
    if not tokens:
        return default
    if len(tokens) != 1:
        joined = " ".join(tokens)
        raise ValueError(f"{where}: expected one coefficient, got '{joined}'")
    return _unit_coeff(tokens[0], where)


def _unit_coeff(token: str, where: str) -> float:
    try:
        value = float(token)
    except ValueError as exc:
        raise ValueError(f"{where}: coefficient must be a number") from exc
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{where}: coefficient must be in [0, 1]")
    return value
