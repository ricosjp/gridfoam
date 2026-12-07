"""End-to-end check that every bundled asset case prepares on its mesh.

Each ``assets/*/*.yaml`` case is prepared through ``Runner``: the mesh is
built, boundary patches are matched, fields are initialized and the
physics modules set up. The test fails when an asset or a change to any
of these packages leaves a bundled case unusable, for example a patch
name that is not on the mesh.

This is not a unit test: ``unit/runner/test_validation.py`` checks the
configuration of the assets alone, which cannot see the mesh.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from gridfoam.meta.config import GridfoamConfig
from gridfoam.runner import Runner

ASSETS = Path(__file__).parents[3] / "assets"
CASES = sorted(ASSETS.glob("*/*.yaml"))


class TestNumerics:
    """Bundled assets prepare on their own meshes."""

    @pytest.mark.parametrize(
        "path", CASES, ids=[str(p.relative_to(ASSETS)) for p in CASES]
    )
    def test_asset_prepares_finite_fields_on_its_mesh(
        self, path: Path, tmp_path: Path
    ) -> None:
        data = yaml.safe_load(path.read_text())
        data["simulator"]["device"] = "cpu"
        data["simulator"]["control"]["output"]["output_dir"] = str(tmp_path)
        case = Runner.from_config(GridfoamConfig.model_validate(data)).prepare()
        assert case.fields
        for field in case.fields.values():
            assert field.grid is case.mesh.grid
            assert torch.isfinite(field.data).all(), field.name
