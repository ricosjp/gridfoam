"""
Example YAML preserves mesh motion and wall settings; invalid boxes and
motion values fail.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from gridfoam.meta.config import GridfoamConfig, RefinementRegionConfig, load_config
from gridfoam.meta.enums import (
    BoundaryConditionType,
    ImmersedBoundaryMethodType,
    MeshMotion,
)


def _repo() -> Path:
    return Path(__file__).resolve().parents[3]


def test_example_cavity_config_loads() -> None:
    """The shipped cavity example must parse without validation errors."""
    config_path = _repo() / "examples" / "cavity" / "gridfoam" / "case.yaml"
    assert config_path.is_file(), f"missing example config: {config_path}"
    cfg = load_config(config_path)
    assert cfg.simulator.device.value in ("cpu", "cuda")
    assert (
        cfg.fluxel.ibm_type is ImmersedBoundaryMethodType.AXIS_PROJECTED
    )
    assert cfg.fluxel.motion is MeshMotion.STATIC


def test_refinement_region_config_validates_box() -> None:
    """A well-formed refinement box must retain name and level."""
    region = RefinementRegionConfig(
        name="wake",
        min=[0.0, -0.1, -0.1],
        max=[1.0, 0.1, 0.1],
        level=2,
    )

    assert region.name == "wake"
    assert region.level == 2


def test_refinement_region_config_rejects_invalid_box() -> None:
    """Degenerate boxes (min == max on an axis) must fail validation."""
    with pytest.raises(ValidationError):
        RefinementRegionConfig(
            min=[0.0, 0.0, 0.0],
            max=[0.0, 1.0, 1.0],
            level=1,
        )


def test_fluxel_motion_dynamic_from_yaml() -> None:
    """The YAML motion value selects dynamic mesh construction."""
    config_path = _repo() / "examples" / "cavity" / "gridfoam" / "case.yaml"
    with open(config_path) as handle:
        raw = yaml.safe_load(handle)
    raw["fluxel"]["motion"] = "dynamic"
    cfg = GridfoamConfig.model_validate(raw)
    assert cfg.fluxel.motion is MeshMotion.DYNAMIC


def test_dynamic_motion_example_configs_load() -> None:
    """
    Both motion examples retain moving-wall BCs and their intended
    refinement settings.
    """
    for rel in (
        "examples/dynamic_motions/update_ib/config.yaml",
        "examples/dynamic_motions/remesh/config.yaml",
    ):
        config_path = _repo() / rel
        assert config_path.is_file(), f"missing example config: {config_path}"
        cfg = load_config(config_path)
        assert cfg.fluxel.motion is MeshMotion.DYNAMIC
        u_wall = cfg.simulator.conditions["U"].boundary["wall"]
        assert u_wall.type is BoundaryConditionType.FIXED_VALUE
        assert list(u_wall.value) == [1.5, 0.0, 0.0]
        p_wall = cfg.simulator.conditions["p"].boundary["wall"]
        assert p_wall.type is BoundaryConditionType.FIXED_FLUX_PRESSURE
        if "update_ib" in rel:
            assert len(cfg.fluxel.refinement_regions) >= 1
        else:
            assert cfg.fluxel.refinement_regions == []


def test_fluxel_motion_rejects_unknown_value() -> None:
    """An unknown YAML motion spelling fails configuration validation."""
    config_path = _repo() / "examples" / "cavity" / "gridfoam" / "case.yaml"
    with open(config_path) as handle:
        raw = yaml.safe_load(handle)
    raw["fluxel"]["motion"] = "moving"
    with pytest.raises(ValidationError):
        GridfoamConfig.model_validate(raw)
