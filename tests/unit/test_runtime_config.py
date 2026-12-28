"""``GRIDFOAM_RUNTIME_TYPE_CHECKS`` tokens and the import hook."""

from __future__ import annotations

import sys

import pytest

from gridfoam.runtime_config import (
    RUNTIME_TYPE_CHECKS_ENV,
    install_runtime_type_checks,
    runtime_type_checks_enabled,
)


class TestErrorHandling:
    """Environment values that are neither true nor false."""

    @pytest.mark.parametrize("token", ["maybe", "2", "enabled"])
    def test_rejects_unknown_token(
        self, monkeypatch: pytest.MonkeyPatch, token: str
    ) -> None:
        monkeypatch.setenv(RUNTIME_TYPE_CHECKS_ENV, token)
        with pytest.raises(ValueError, match=RUNTIME_TYPE_CHECKS_ENV):
            runtime_type_checks_enabled()


class TestFlagParsing:
    """Environment values that parse to a flag."""

    def test_unset_variable_uses_the_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(RUNTIME_TYPE_CHECKS_ENV, raising=False)
        assert runtime_type_checks_enabled() is False
        assert runtime_type_checks_enabled(default=True) is True

    @pytest.mark.parametrize(
        ("token", "expected"),
        [
            ("1", True),
            ("true", True),
            ("yes", True),
            ("on", True),
            (" YES ", True),
            ("0", False),
            ("false", False),
            ("no", False),
            ("off", False),
            ("", False),
            (" Off ", False),
        ],
    )
    def test_token_overrides_default(
        self, monkeypatch: pytest.MonkeyPatch, token: str, expected: bool
    ) -> None:
        monkeypatch.setenv(RUNTIME_TYPE_CHECKS_ENV, token)
        assert runtime_type_checks_enabled(default=not expected) is expected


class TestImportHook:
    """Installation of the runtime type-check import hook."""

    def test_installs_import_hook_for_gridfoam(self) -> None:
        before = {id(hook) for hook in sys.meta_path}
        install_runtime_type_checks()
        added = [hook for hook in sys.meta_path if id(hook) not in before]
        try:
            assert any(
                getattr(hook, "modules", None) == ["gridfoam"] for hook in added
            )
        finally:
            for hook in added:
                sys.meta_path.remove(hook)
