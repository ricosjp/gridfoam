"""Keep CodeTour navigation, examples and translations in sync."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_TOURS = _ROOT / ".tours"
_COMMAND = re.compile(r"^uv run .+", re.MULTILINE)


def _load(language: str) -> dict[Path, dict[str, Any]]:
    directory = _TOURS / language
    return {
        path.relative_to(directory): json.loads(path.read_text())
        for path in sorted(directory.rglob("*.tour"))
    }


_EN = _load("en")
_JA = _load("ja")


def _route(tour: dict[str, Any]) -> list[tuple[Any, ...]]:
    """Compare locations and commands without comparing translated prose."""
    return [
        (
            step.get("file"),
            step.get("pattern"),
            step.get("line"),
            step.get("directory"),
            _COMMAND.findall(step["description"]),
        )
        for step in tour["steps"]
    ]


class TestCodeTours:
    def test_matching_tours(self) -> None:
        assert _EN and _EN.keys() == _JA.keys()

    @pytest.mark.parametrize("name", _EN, ids=str)
    def test_matching_steps(self, name: Path) -> None:
        assert _EN[name]["steps"]
        assert _route(_EN[name]) == _route(_JA[name])

    @pytest.mark.parametrize("tours", [_EN, _JA], ids=["en", "ja"])
    def test_next_tour_stays_in_sequence(
        self, tours: dict[Path, dict[str, Any]]
    ) -> None:
        titles = [tour["title"] for tour in tours.values()]
        assert len(titles) == len(set(titles))
        for folder in {path.parent for path in tours}:
            sequence = [t for p, t in tours.items() if p.parent == folder]
            following = [t["title"] for t in sequence[1:]]
            assert [t.get("nextTour") for t in sequence] == [*following, None]

    @pytest.mark.parametrize("name", _EN, ids=str)
    def test_step_locations(self, name: Path) -> None:
        for index, step in enumerate(_EN[name]["steps"], start=1):
            location = f"{name} step {index}"
            if "directory" in step:
                assert (_ROOT / step["directory"]).is_dir(), location
                continue
            path = _ROOT / step["file"]
            assert path.is_file(), location
            text = path.read_text()
            if "pattern" in step:
                matches = re.findall(step["pattern"], text, re.MULTILINE)
                assert len(matches) == 1, (location, step["pattern"], matches)
            if "line" in step:
                line = step["line"]
                assert isinstance(line, int), location
                assert 1 <= line <= len(text.splitlines()), location

    def test_python_commands_match_the_guides(self) -> None:
        guides = [
            _ROOT / "assets/README.md",
            _ROOT / "docs/source/user_guide/quickstart.rst",
            *sorted((_ROOT / "docs/source/examples").glob("*.rst")),
        ]
        documented = {
            line.strip().removeprefix("$ ")
            for guide in guides
            for line in guide.read_text().splitlines()
        }
        commands = {
            command
            for tour in _EN.values()
            for step in tour["steps"]
            for command in _COMMAND.findall(step["description"])
            if command.startswith("uv run python ")
        }
        assert commands
        assert not commands - documented
