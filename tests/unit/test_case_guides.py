"""Check case discovery, plots and measurements."""

import csv
import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SOURCE = _ROOT / "docs/source"


@pytest.mark.parametrize("suite", ["verifications", "validations"])
def test_case_pages_cover_all_runs_and_outputs(suite: str) -> None:
    """Check required data for an offline build."""
    index = (_SOURCE / suite / "index.rst").read_text()
    cases = sorted((_ROOT / suite).glob("*/*/run.py"))
    assert cases
    for script in cases:
        name = script.parent.relative_to(_ROOT)
        page = _SOURCE / name.with_suffix(".rst")
        body = page.read_text()
        assert f"   {name.relative_to(suite)}\n" in index, page
        assert f"uv run python -m {'.'.join(name.parts)}.run" in body, page
        assert 0 < body.index("Results\n---") < body.index("Setup\n---"), page
        assert "Reproduce\n---" in body, page
        for image in re.findall(
            r"^\.\. figure:: /_static/(.+\.png)$", body, re.M
        ):
            assert (_ROOT / name / "plots" / Path(image).name).is_file(), page
        for table in script.parent.glob("plots/*.csv"):
            assert f":file: /_static/{name}/{table.name}" in body, page
            with table.open() as stream:
                header, *rows = csv.reader(stream)
            assert rows and all(len(row) == len(header) for row in rows), table
