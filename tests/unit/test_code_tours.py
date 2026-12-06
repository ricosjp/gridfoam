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


def _file_steps() -> list[tuple[str, dict[str, object]]]:
    steps = []
    for tour in _TOURS:
        name = str(tour.relative_to(_ROOT / ".tours"))
        for index, step in enumerate(json.loads(tour.read_text())["steps"]):
            if "file" in step:
                steps.append((f"{name}#{index}", step))
    return steps


_STEPS = _file_steps()


class TestCodeTours:
    """Tour steps are discovered and each points at existing code."""

    def test_tours_are_found(self) -> None:
        assert _STEPS, "no CodeTour steps with a file were found"

    @pytest.mark.parametrize(
        "step", [s for _, s in _STEPS], ids=[i for i, _ in _STEPS]
    )
    def test_step_points_at_code(self, step: dict[str, object]) -> None:
        path = _ROOT / str(step["file"])
        assert path.is_file(), f"missing file {step['file']}"
        text = path.read_text()
        if "pattern" in step:
            matches = re.findall(str(step["pattern"]), text, re.MULTILINE)
            assert len(matches) == 1, (
                f"pattern {step['pattern']!r} matches {len(matches)} times"
            )
        if "line" in step:
            line = step["line"]
            assert isinstance(line, int)
            assert 1 <= line <= len(text.splitlines())
