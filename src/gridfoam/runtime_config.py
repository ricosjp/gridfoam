"""Toggle jaxtyping and beartype checks for ``gridfoam`` imports."""

from __future__ import annotations

import os

from beartype import BeartypeConf, beartype
from jaxtyping import install_import_hook

RUNTIME_TYPE_CHECKS_ENV = "GRIDFOAM_RUNTIME_TYPE_CHECKS"
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off", ""}

# PEP 484 numeric tower: an ``int`` is accepted where ``float`` is annotated.
typechecker = beartype(conf=BeartypeConf(is_pep484_tower=True))
TYPECHECKER = f"{__name__}.typechecker"


def runtime_type_checks_enabled(*, default: bool = False) -> bool:
    """Return whether the runtime-check environment flag is enabled.

    Parameters
    ----------
    default : bool, optional
        Result when ``GRIDFOAM_RUNTIME_TYPE_CHECKS`` is unset.

    Returns
    -------
    bool
        Whether the flag is enabled.

    Raises
    ------
    ValueError
        The variable is set to a value other than a recognized true or
        false token.
    """
    value = os.environ.get(RUNTIME_TYPE_CHECKS_ENV)
    if value is None:
        return default
    v = value.strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    raise ValueError(
        f"{RUNTIME_TYPE_CHECKS_ENV}={value!r}; "
        + f"expected one of {sorted(_TRUE | _FALSE)}"
    )


def install_runtime_type_checks() -> None:
    """Install jaxtyping's import hook for the ``gridfoam`` package.

    Must run before those modules are imported for the first time; modules
    already in ``sys.modules`` are not re-instrumented.
    """
    _ = install_import_hook("gridfoam", TYPECHECKER)
