"""CodeTour steps still point at existing code.

Each step of a ``.tours/**/*.tour`` file that names a ``file`` must find
it, and a step that locates its line with ``pattern`` must match exactly
once, so renames and moves cannot silently break the guided tours.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_TOURS = sorted((_ROOT / ".tours").rglob("*.tour"))


type Target = tuple[str, str | None, int | None]


def _file_steps() -> dict[Target, list[str]]:
    """Keep all tour references in the test ID for each distinct location."""
    targets: dict[Target, list[str]] = {}
    for tour in _TOURS:
        name = tour.relative_to(_ROOT / ".tours")
        for index, step in enumerate(json.loads(tour.read_text())["steps"]):
            if "file" not in step:
                continue
            source = f"{name}#{index}"
            if "line" in step and not isinstance(step["line"], int):
                raise ValueError(f"{source} requires an integer line")
            pattern = str(step["pattern"]) if "pattern" in step else None
            target = (str(step["file"]), pattern, step.get("line"))
            targets.setdefault(target, []).append(source)
    return targets


_TARGETS = _file_steps()


class TestCodeTours:
    """Tour steps are discovered and each points at existing code."""

    def test_tours_are_found(self) -> None:
        assert _TARGETS, "no CodeTour steps with a file were found"

    @pytest.mark.parametrize(
        ("file", "pattern", "line"),
        list(_TARGETS),
        ids=[" + ".join(sources) for sources in _TARGETS.values()],
    )
    def test_step_points_at_code(
        self, file: str, pattern: str | None, line: int | None
    ) -> None:
        path = _ROOT / file
        assert path.is_file(), f"missing file {file}"
        text = path.read_text()
        if pattern is not None:
            matches = re.findall(pattern, text, re.MULTILINE)
            assert len(matches) == 1, (
                f"pattern {pattern!r} matches {len(matches)} times"
            )
        if line is not None:
            assert 1 <= line <= len(text.splitlines())
