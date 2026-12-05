from __future__ import annotations

from dataclasses import dataclass

from gridfoam.meta.config.base import Float3, Float4


@dataclass(frozen=True)
class Transformation:
    """Rigid translation and rotation of the immersed surface mesh."""

    translation: Float3 = (0.0, 0.0, 0.0)
    rotation_quaternion: Float4 = (1.0, 0.0, 0.0, 0.0)


IDENTITY_TRANSFORMATION = Transformation()
