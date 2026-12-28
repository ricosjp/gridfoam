"""Render saved motorBike results without importing the simulation stack."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from tests.profile.history import (
    DATA_SCRIPT,
    PUBLISHED,
    RUNS,
    load_runs,
    write_data,
)

if TYPE_CHECKING:
    from sphinx.application import Sphinx


def _assets(app: Sphinx, pagename: str, *args: object) -> None:
    if (
        pagename.startswith("performance/")
        and pagename != "performance/methodology"
    ):
        app.add_css_file("performance.css")
        app.add_js_file("performance-data.js")
        app.add_js_file("performance.js")


def _write_data(app: Sphinx, error: Exception | None) -> None:
    if error or app.builder.format != "html":
        return
    runs = load_runs(None if os.environ.get("CI") else RUNS, PUBLISHED)
    write_data(Path(app.outdir) / DATA_SCRIPT, runs)


def setup(app: Sphinx) -> dict[str, bool]:
    """Stage the data after Sphinx has copied static assets."""
    app.connect("html-page-context", _assets)
    app.connect("build-finished", _write_data)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
