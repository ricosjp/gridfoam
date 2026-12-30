"""Test shared geometry and the actual dictionaries consumed by each solver."""

import struct
from pathlib import Path

import numpy as np
import pytest
from experiments.re_vs_cd.cases import (
    MESHES,
    Trial,
    gridfoam_config,
    parameters,
    render_openfoam,
)

from gridfoam.meta.config import CartesianDomainConfig


def trial(
    name: str = "sphere",
    re: float = 10,
    mesh: str = "coarse",
) -> Trial:
    return Trial(parameters().by_name(name), re, mesh)


def test_centered_cylinder_spans_the_slab():
    case = trial("cylinder")
    with open(case.shape.mesh_path, "rb") as f:
        f.seek(80)
        (count,) = struct.unpack("<I", f.read(4))
        triangles = np.fromfile(f, dtype="3f, (3,3)f, u2", count=count)
    points = triangles["f1"].reshape(-1, 3)
    assert np.allclose(points.min(axis=0), [-0.5, -0.5, -4])
    assert np.allclose(points.max(axis=0), [0.5, 0.5, 4])
    assert case.shape.A_ref == 1
    assert case.bounds == ((-15, -15, -0.5), (30, 15, 0.5))
    assert parameters().Re == [0.5, 1, 2, 5, 10, 20, 40, 100]


@pytest.mark.parametrize(
    "name,width", [("sphere", 1), ("cylinder", 1), ("cube", 0)]
)
def test_surface_expansion_is_fixed_across_resolutions(
    tmp_path: Path, name: str, width: int
):
    for mesh in MESHES:
        cfg = gridfoam_config(trial(name, mesh=mesh), tmp_path, "cpu")
        assert cfg.fluxel.n_cells_between_levels == width


@pytest.mark.parametrize(
    "mesh,level", [("coarse", 2), ("medium", 3), ("fine", 4)]
)
def test_refinement_reaches_both_solvers(tmp_path: Path, mesh: str, level: int):
    case = trial(mesh=mesh)
    cfg = gridfoam_config(case, tmp_path / "gf", "cpu")
    assert cfg.fluxel.target_level == level == MESHES[mesh]
    assert isinstance(cfg.fluxel.domain, CartesianDomainConfig)
    assert tuple(cfg.fluxel.domain.lower) == (-15, -15, -15)
    assert tuple(cfg.fluxel.domain.upper) == (30, 15, 15)
    assert tuple(cfg.fluxel.root_resolution) == (90, 60, 60)
    assert cfg.fluxel.n_leaf_refinement == 0
    render_openfoam(case, tmp_path / "of")
    system = tmp_path / "of/system"
    assert "(90 60 60)" in (system / "blockMeshDict").read_text()
    snappy = (system / "snappyHexMeshDict").read_text()
    assert f"level ({level} {level});" in snappy
    assert f"levels ((1E15 {level - 1}));" in snappy


@pytest.mark.parametrize(
    "name,re,transient",
    [
        ("cylinder", 40, False),
        ("cylinder", 100, True),
        ("sphere", 100, False),
        ("cube", 100, False),
    ],
)
def test_shared_flow_settings(
    tmp_path: Path, name: str, re: float, transient: bool
):
    case = trial(name, re)
    assert case.transient is transient
    cfg = gridfoam_config(case, tmp_path / "gf", "cpu")
    post = cfg.simulator.post_processing
    assert post and post.force_coeff and post.force_coeff.write_interval == 1
    assert cfg.simulator.control.delta_t == case.dt
    assert cfg.simulator.fv_solution.steady is not transient
    target = tmp_path / "of"
    render_openfoam(case, target)
    system = target / "system"
    solver = "pimpleFoam" if transient else "simpleFoam"
    assert solver in (system / "controlDict").read_text()
    assert ("PIMPLE" if transient else "SIMPLE") in (
        system / "fvSolution"
    ).read_text()
    assert "liftDir         (0 1 0)" in (system / "forceCoeffs").read_text()
    assert "(-15 -15 " in (system / "blockMeshDict").read_text()
    assert (
        "linearUpwind grad(U)" in (system / "fvSchemes").read_text()
    ) is transient
    assert "bounded Gauss upwind" not in (system / "fvSchemes").read_text()


def test_speed_is_used_for_inlet_and_viscosity(tmp_path: Path):
    shape = parameters().by_name("sphere").model_copy(update={"magU_ref": 2.0})
    case = Trial(shape, 10, "coarse")
    render_openfoam(case, tmp_path / "of")
    assert case.nu == 0.2
    assert "uniform (2.0 0 0)" in (tmp_path / "of/0.orig/U").read_text()
    assert "0.2;" in (tmp_path / "of/constant/transportProperties").read_text()


def test_steady_runner_cannot_stop_on_last_pressure_corrector(tmp_path: Path):
    simple = gridfoam_config(
        trial(), tmp_path, "cpu"
    ).simulator.fv_solution.SIMPLE
    assert simple is not None and not simple.residual_control
