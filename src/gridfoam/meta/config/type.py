"""Shared configuration types, aliases and validation helpers."""

from pydantic import BaseModel

type TensorValue = float | list[TensorValue]
type Int3 = tuple[int, int, int]
type Float3 = tuple[float, float, float]
type Float4 = tuple[float, float, float, float]
type Bool3 = tuple[bool, bool, bool]


class NotBindable:
    """Marker: keep this ``float`` on the config instead of a binding."""


class OpenFoamModel(
    BaseModel, frozen=True, validate_by_alias=True, serialize_by_alias=True
):
    """Case fragment with snake_case attributes and OpenFOAM YAML aliases."""
