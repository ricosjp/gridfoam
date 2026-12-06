"""CaseMesh: the collapsed 2-D mesh of a refined one-cell-thick case.

The slip channel has ``empty`` front and back patches.  A refinement box
splits the thickness, so the case mesh merges the stacks back into one
layer and the snapshots expand the fields onto the Fluxel cells again.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv
import torch

from gridfoam.io.snapshot import read_field_snapshot
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.config.mesh import RefinementRegionConfig
from gridfoam.meta.enums import BoundaryKind
from gridfoam.runner.mesh import CaseMesh
from gridfoam.runner.runner import Runner

type CaseFactory = Callable[..., GridfoamConfig]


def _refined(config: GridfoamConfig) -> GridfoamConfig:
    """Copy of ``config`` with the centre of the channel refined once."""
    region = RefinementRegionConfig(
        min=(0.25, 0.25, 0.0), max=(0.75, 0.75, 0.1), level=1
    )
    fluxel = config.fluxel.model_copy(
        update={"target_level": 1, "refinement_regions": [region]}
    )
    return config.model_copy(update={"fluxel": fluxel})


def _debug_faces(config: GridfoamConfig) -> GridfoamConfig:
    """Copy of ``config`` that also saves face fields."""
    simulator = config.simulator
    control = simulator.control
    output = control.output.model_copy(update={"debug_face": True})
    control = control.model_copy(update={"output": output})
    simulator = simulator.model_copy(update={"control": control})
    return config.model_copy(update={"simulator": simulator})


class TestNumerics:
    """Mesh, solution and snapshots of the collapsed case."""

    def test_refined_case_mesh_is_collapsed_to_one_layer(
        self, flow_case: CaseFactory
    ) -> None:
        mesh = CaseMesh.from_config(_refined(flow_case(resolution=(8, 8, 1))))
        grid = mesh.grid
        assert grid.collapse_map is not None
        assert mesh.fluxel_mesh.n_cells == 48 + 16 * 8
        assert grid.num_cells == 48 + 16 * 4
        torch.testing.assert_close(
            grid.cell_centers[:, 2],
            torch.full((grid.num_cells,), 0.05, dtype=grid.dtype),
        )

    def test_uniform_channel_is_not_collapsed(
        self, flow_case: CaseFactory
    ) -> None:
        mesh = CaseMesh.from_config(flow_case(resolution=(8, 8, 1)))
        assert mesh.grid.collapse_map is None
        assert mesh.grid.num_cells == 64

    def test_uniform_stream_stays_exact_on_collapsed_mesh(
        self, flow_case: CaseFactory
    ) -> None:
        """A uniform slip-channel stream is an exact discrete solution."""
        config = _refined(flow_case(resolution=(8, 8, 1), end_time=3))
        state = Runner(config).run()
        expected = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
        torch.testing.assert_close(
            state.velocity.data,
            expected.expand_as(state.velocity.data),
            atol=1e-6,
            rtol=0.0,
        )

    def test_snapshots_describe_the_merged_mesh(
        self, flow_case: CaseFactory, tmp_path: Path
    ) -> None:
        config = _refined(flow_case(resolution=(8, 8, 1), end_time=1))
        Runner(config).run()
        out = tmp_path / "out"
        snapshots = sorted((out / "snapshots").glob("fields_*.npz"))
        assert snapshots
        velocity = read_field_snapshot(snapshots[-1]).cells["U"].values
        assert velocity.shape == (48 + 16 * 4, 3)
        with np.load(out / "snapshots" / "grid_000000.npz") as mesh:
            assert mesh["cell_corners"].shape == (48 + 16 * 4, 8, 3)
        cells = pv.read(sorted(out.glob("*.vtu"))[-1])
        assert cells.n_cells == 48 + 16 * 4
        np.testing.assert_allclose(cells.cell_data["U"], velocity)

    def test_face_snapshots_follow_the_merged_faces(
        self, flow_case: CaseFactory, tmp_path: Path
    ) -> None:
        config = _debug_faces(
            _refined(flow_case(resolution=(8, 8, 1), end_time=1))
        )
        mesh = CaseMesh.from_config(config)
        Runner(config).run()
        out = tmp_path / "out"
        faces = pv.read(sorted(out.glob("*.vtp"))[-1])
        grid = mesh.grid
        expected = (
            grid.internal.num_single_faces
            + grid.boundary_side_size(BoundaryKind.DOMAIN)
            + 2 * grid.boundary_side_size(BoundaryKind.IMMERSED)
        )
        assert faces.n_cells == expected
        assert "phi" in faces.cell_data


class TestErrorHandling:
    """Refinement that does not span the thickness is rejected."""

    def test_partial_thickness_refinement_is_rejected(
        self, flow_case: CaseFactory
    ) -> None:
        config = flow_case(resolution=(8, 8, 1))
        region = RefinementRegionConfig(
            min=(0.25, 0.25, 0.0), max=(0.75, 0.75, 0.02), level=2
        )
        fluxel = config.fluxel.model_copy(
            update={"target_level": 2, "refinement_regions": [region]}
        )
        with pytest.raises(ValueError, match="varies along the empty"):
            CaseMesh.from_config(config.model_copy(update={"fluxel": fluxel}))


class TestSchemeWarning:
    """Refined meshes warn about first-order hanging-face schemes."""

    def test_uncorrected_schemes_on_refined_mesh_warn(
        self, flow_case: CaseFactory, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="gridfoam.runner.mesh"):
            CaseMesh.from_config(_refined(flow_case(resolution=(8, 8, 1))))
        assert "first-order" in caplog.text
        assert "laplacianSchemes.default" in caplog.text

    def test_corrected_schemes_do_not_warn(
        self, flow_case: CaseFactory, caplog: pytest.LogCaptureFixture
    ) -> None:
        config = _refined(flow_case(resolution=(8, 8, 1)))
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

    def test_uniform_mesh_does_not_warn(
        self, flow_case: CaseFactory, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="gridfoam.runner.mesh"):
            CaseMesh.from_config(flow_case(resolution=(8, 8, 1)))
        assert "first-order" not in caplog.text
