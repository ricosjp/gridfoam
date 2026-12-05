"""Tensor state exchanged between adjoint problems and methods."""

from __future__ import annotations

from torch import Tensor

type TensorState = tuple[Tensor, ...]
