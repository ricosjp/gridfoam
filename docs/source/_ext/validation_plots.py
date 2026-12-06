"""Run verification and validation scripts during the Sphinx build.

Each ``verifications/**/run.py`` and ``validations/**/run.py`` writes PNG
files under ``plots/``.  This extension re-runs a script when its sources
(the script, its ``case.yaml`` and the shared ``_*.py`` modules above
it) are newer than those plots (or when plots are missing), then copies the
PNGs into ``docs/source/_static/verifications/`` or
``docs/source/_static/validations/`` so the RST pages can embed them.

Set ``GRIDFOAM_SKIP_VALIDATION_PLOTS=1`` to skip execution and only
stage existing PNGs.  Set ``GRIDFOAM_FORCE_VALIDATION_PLOTS=1`` to
re-run every script regardless of timestamps.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from sphinx.application import Sphinx
from sphinx.util import logging

LOGGER = logging.getLogger(__name__)


def setup(app: Sphinx) -> dict[str, object]:
    """Register the builder hook that refreshes validation plots."""
    app.connect("builder-inited", _refresh_plots)
    return {
        "version": "0.1",
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }


_ROOTS = ("verifications", "validations")


def _refresh_plots(app: Sphinx) -> None:
    """Run stale cases and copy PNGs into ``_static/<root>``."""
    repo = Path(app.confdir).resolve().parents[1]
    skip = os.environ.get("GRIDFOAM_SKIP_VALIDATION_PLOTS") == "1"
    force = os.environ.get("GRIDFOAM_FORCE_VALIDATION_PLOTS") == "1"
    for root in _ROOTS:
        staged = Path(app.confdir) / "_static" / root
        cases = sorted(repo.glob(f"{root}/**/run.py"))
        if not cases:
            LOGGER.warning("no %s/**/run.py scripts found", root)
            continue
        for script in cases:
            case_dir = script.parent
            rel = case_dir.relative_to(repo)
            if not skip and (force or _is_stale(case_dir, repo)):
                LOGGER.info("running %s", rel)
                _run(script, repo)
            _stage_plots(case_dir, staged / case_dir.relative_to(repo / root))


def _is_stale(case_dir: Path, repo: Path) -> bool:
    """True when sources are newer than every PNG, or no PNG exists."""
    plot_dir = case_dir / "plots"
    plots = sorted(plot_dir.glob("*.png")) if plot_dir.is_dir() else []
    if not plots:
        return True
    newest_plot = max(path.stat().st_mtime for path in plots)
    sources = [case_dir / "run.py", *_shared_modules(case_dir, repo)]
    case_yaml = case_dir / "case.yaml"
    if case_yaml.is_file():
        sources.append(case_yaml)
    newest_source = max(path.stat().st_mtime for path in sources)
    return newest_source > newest_plot


def _shared_modules(case_dir: Path, repo: Path) -> list[Path]:
    """Shared ``_*.py`` modules a case may import.

    These are the modules in the folders between the case and the
    repository root, plus ``verifications/_common.py``, which the
    validations import too.
    """
    modules = [repo / "verifications" / "_common.py"]
    for folder in case_dir.parents:
        if folder == repo:
            break
        modules.extend(sorted(folder.glob("_*.py")))
    return [path for path in dict.fromkeys(modules) if path.is_file()]


def _run(script: Path, repo: Path) -> None:
    """Execute one validation as a module from the repository root."""
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    module = ".".join(script.relative_to(repo).with_suffix("").parts)
    completed = subprocess.run(
        [sys.executable, "-m", module],
        cwd=repo,
        env=env,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"validation failed ({completed.returncode}): {script}"
        )


def _stage_plots(case_dir: Path, destination: Path) -> None:
    """Copy PNG plots into the Sphinx static tree."""
    plot_dir = case_dir / "plots"
    if not plot_dir.is_dir():
        LOGGER.warning("no plots directory for %s", case_dir)
        return
    plots = sorted(plot_dir.glob("*.png"))
    if not plots:
        LOGGER.warning("no PNG plots for %s", case_dir)
        return
    destination.mkdir(parents=True, exist_ok=True)
    for plot in plots:
        shutil.copy2(plot, destination / plot.name)
