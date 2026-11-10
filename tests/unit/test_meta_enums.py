"""
Configuration enums map to PyTorch devices, dtypes, norm orders, and fluxel
directions.
"""

from __future__ import annotations

import pytest
import torch
from fluxel import Direction

from gridfoam.meta.enums import (
    DeviceType,
    DomainBoundaryPatch,
    NormType,
    PrecisionType,
)


def test_device_type_to_torch_device_cpu() -> None:
    """CPU device enum maps to ``torch.device("cpu")``."""
    assert DeviceType.CPU.to_torch() == torch.device("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_device_type_to_torch_device_cuda() -> None:
    """CUDA device enum maps to ``torch.device("cuda")`` when available."""
    assert DeviceType.CUDA.to_torch() == torch.device("cuda")


def test_norm_type_to_norm_order() -> None:
    """Norm enums convert to the order expected by a p-norm."""
    assert NormType.L_1.to_order() == 1.0
    assert NormType.L_2.to_order() == 2.0
    assert NormType.L_inf.to_order() == float("inf")


def test_precision_type_to_torch_dtype() -> None:
    """Precision enums map to the corresponding torch dtypes."""
    assert PrecisionType.FLOAT32.to_torch() is torch.float32
    assert PrecisionType.FLOAT64.to_torch() is torch.float64


@pytest.mark.parametrize(
    "patch, direction",
    [
        (DomainBoundaryPatch.X_MINUS, Direction.XMinus),
        (DomainBoundaryPatch.X_PLUS, Direction.XPlus),
        (DomainBoundaryPatch.Y_MINUS, Direction.YMinus),
        (DomainBoundaryPatch.Y_PLUS, Direction.YPlus),
        (DomainBoundaryPatch.Z_MINUS, Direction.ZMinus),
        (DomainBoundaryPatch.Z_PLUS, Direction.ZPlus),
    ],
)
def test_domain_boundary_patch_to_direction(
    patch: DomainBoundaryPatch, direction: Direction
) -> None:
    """Each domain boundary patch maps to the matching fluxel direction id."""
    assert patch.direction_id == direction.value
