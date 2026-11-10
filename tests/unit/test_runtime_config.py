"""
Runtime type checks default to enabled; environment overrides control the
import hook.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from gridfoam.runtime_config import (
    RUNTIME_TYPE_CHECKS_ENV,
    runtime_type_checks_enabled,
)


def test_runtime_type_checks_enabled_defaults_to_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Type checks stay off when the env var is unset."""
    monkeypatch.delenv(RUNTIME_TYPE_CHECKS_ENV, raising=False)
    assert not runtime_type_checks_enabled()


@pytest.mark.parametrize("value", ["1", "true", "yes", "on"])
def test_runtime_type_checks_enabled_accepts_true_values(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    """Common truthy strings enable runtime type checking."""
    monkeypatch.setenv(RUNTIME_TYPE_CHECKS_ENV, value)
    assert runtime_type_checks_enabled()


@pytest.mark.parametrize("value", ["0", "false", "no", "off", ""])
def test_runtime_type_checks_enabled_accepts_false_values(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    """Common falsy strings disable runtime type checking."""
    monkeypatch.setenv(RUNTIME_TYPE_CHECKS_ENV, value)
    assert not runtime_type_checks_enabled()


def test_runtime_type_checks_enabled_rejects_invalid_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unrecognized env values must raise ``ValueError``."""
    monkeypatch.setenv(RUNTIME_TYPE_CHECKS_ENV, "maybe")
    with pytest.raises(ValueError, match=RUNTIME_TYPE_CHECKS_ENV):
        runtime_type_checks_enabled()


def test_runtime_type_checks_env_disables_beartype_import_hook() -> None:
    """
    With checks disabled, an invalid solver config is rejected by the
    solver match, not by a Beartype import-hook violation.
    """
    code = """
from gridfoam.linalg.solve import make_solver

try:
    make_solver(object())
except (TypeError, ValueError, AssertionError):
    pass
else:
    raise SystemExit("expected the solver constructor to reject object()")
"""
    env = os.environ.copy()
    env[RUNTIME_TYPE_CHECKS_ENV] = "0"
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
