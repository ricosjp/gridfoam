from __future__ import annotations

from dataclasses import dataclass, replace

from gridfoam.meta.config.base import Float3, Float4


@dataclass(frozen=True)
class Transformation:
    """Rigid translation and rotation of the immersed surface mesh."""

    translation: Float3 = (0.0, 0.0, 0.0)
    rotation_quaternion: Float4 = (1.0, 0.0, 0.0, 0.0)

    def translate(self, translation: Float3) -> Transformation:
        """Return a copy with the supplied translation offset.

        Parameters
        ----------
        translation : Float3
            Offset that replaces the stored translation.

        Returns
        -------
        Transformation
            Copy whose translation is ``translation``.
        """
        return replace(self, translation=translation)

    def rotate(self, rotation_quaternion: Float4) -> Transformation:
        """Return a copy with the supplied rotation quaternion.

        Parameters
        ----------
        rotation_quaternion : Float4
            Quaternion that replaces the stored rotation.

        Returns
        -------
        Transformation
            Copy whose rotation is ``rotation_quaternion``.
        """
        return replace(self, rotation_quaternion=rotation_quaternion)


IDENTITY_TRANSFORMATION = Transformation()
