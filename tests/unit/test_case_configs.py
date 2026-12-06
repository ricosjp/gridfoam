"""Every case file outside the library validates against the current schema.

Examples, experiments, validations and verifications run outside the
default suite, so a schema change would otherwise leave their YAML case
files broken until someone runs them. A case file is any tracked
``*.yaml`` or ``*.yml`` whose top level has ``simulator``; Jinja templates
are rendered by their scripts and are not checked here.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from gridfoam.meta.config import load_config

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT_DIRS = ("examples", "experiments", "validations", "verifications")


def _case_files() -> list[Path]:
    files = []
    for directory in _SCRIPT_DIRS:
        for pattern in ("*.yaml", "*.yml"):
            for path in sorted((_ROOT / directory).rglob(pattern)):
                if "outputs" in path.relative_to(_ROOT).parts:
                    continue
                data = yaml.safe_load(path.read_text())
                if isinstance(data, dict) and "simulator" in data:
                    files.append(path)
    return files


_CASES = _case_files()


class TestCaseConfigs:
    """Case files are discovered and each validates."""

    def test_case_files_are_found(self) -> None:
        assert _CASES, "no case files found; check _SCRIPT_DIRS"

    @pytest.mark.parametrize(
        "path", _CASES, ids=[str(p.relative_to(_ROOT)) for p in _CASES]
    )
    def test_case_file_validates(self, path: Path) -> None:
        load_config(path)
