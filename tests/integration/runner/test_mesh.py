"""CaseMesh: the collapsed 2-D mesh of a refined one-cell-thick case.

The slip channel has ``empty`` front and back patches.  A refinement box
splits the thickness, so the case mesh merges the stacks back into one
layer.  Snapshots of the merged mesh are tested in ``test_output.py``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch
from tests.helpers.cases import build_flow_case, refine_center

from gridfoam.meta.config.mesh import RefinementRegionConfig
from gridfoam.runner.mesh import CaseMesh
from gridfoam.runner.runner import Runner


class TestNumerics:
    """Mesh and solution of the collapsed case."""

    def test_refined_case_mesh_is_collapsed_to_one_layer(
        self, tmp_path: Path
    ) -> None:
        mesh = CaseMesh.from_config(
            refine_center(build_flow_case(tmp_path, resolution=(8, 8, 1)))
        )
        grid = mesh.grid
        assert grid.collapse_map is not None
        assert mesh.fluxel_mesh.n_cells == 48 + 16 * 8
        assert grid.num_cells == 48 + 16 * 4
        torch.testing.assert_close(
            grid.cell_centers[:, 2],
            torch.full((grid.num_cells,), 0.05, dtype=grid.dtype),
        )

    def test_uniform_channel_is_not_collapsed(self, tmp_path: Path) -> None:
        mesh = CaseMesh.from_config(
            build_flow_case(tmp_path, resolution=(8, 8, 1))
        )
        assert mesh.grid.collapse_map is None
        assert mesh.grid.num_cells == 64

    def test_uniform_stream_stays_exact_on_collapsed_mesh(
        self, tmp_path: Path
    ) -> None:
        """A uniform slip-channel stream is an exact discrete solution."""
        config = refine_center(
            build_flow_case(tmp_path, resolution=(8, 8, 1), end_time=3)
        )
        state = Runner(config).run()
        expected = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
        torch.testing.assert_close(
            state.velocity.data,
            expected.expand_as(state.velocity.data),
            atol=1e-6,
            rtol=0.0,
        )


class TestErrorHandling:
    """Unsupported refinement is rejected; first-order schemes warn."""

    def test_partial_thickness_refinement_is_rejected(
        self, tmp_path: Path
    ) -> None:
        config = build_flow_case(tmp_path, resolution=(8, 8, 1))
        region = RefinementRegionConfig(
            min=(0.25, 0.25, 0.0), max=(0.75, 0.75, 0.02), level=2
        )
        fluxel = config.fluxel.model_copy(
            update={"target_level": 2, "refinement_regions": [region]}
        )
        with pytest.raises(ValueError, match="varies along the empty"):
            CaseMesh.from_config(config.model_copy(update={"fluxel": fluxel}))

    def test_uncorrected_schemes_on_refined_mesh_warn(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="gridfoam.runner.mesh"):
            CaseMesh.from_config(
                refine_center(build_flow_case(tmp_path, resolution=(8, 8, 1)))
            )
        assert "first-order" in caplog.text
        assert "laplacianSchemes.default" in caplog.text

    def test_corrected_schemes_on_refined_mesh_do_not_warn(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        config = refine_center(build_flow_case(tmp_path, resolution=(8, 8, 1)))
        schemes = config.simulator.fv_schemes.model_validate(
            {
                **config.simulator.fv_schemes.model_dump(by_alias=True),
                "laplacianSchemes": {"default": "Gauss linear corrected"},
                "snGradSchemes": {"default": "corrected"},
            }
        )
        simulator = config.simulator.model_copy(update={"fv_schemes": schemes})
        with caplog.at_level(logging.WARNING, logger="gridfoam.runner.mesh"):
            CaseMesh.from_config(
                config.model_copy(update={"simulator": simulator})
            )
        assert "first-order" not in caplog.text

    def test_uncorrected_schemes_on_uniform_mesh_do_not_warn(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="gridfoam.runner.mesh"):
            CaseMesh.from_config(
                build_flow_case(tmp_path, resolution=(8, 8, 1))
            )
        assert "first-order" not in caplog.text
