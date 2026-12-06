"""Every bundled asset case builds its mesh, fields and models."""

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
        # Parsing alone misses patch names that are not on the mesh.
        data = yaml.safe_load(path.read_text())
        data["simulator"]["device"] = "cpu"
        data["simulator"]["control"]["output"]["output_dir"] = str(tmp_path)
        case = Runner.from_config(GridfoamConfig.model_validate(data)).prepare()
        assert case.fields
        for field in case.fields.values():
            assert field.grid is case.mesh.grid
            assert torch.isfinite(field.data).all(), field.name
