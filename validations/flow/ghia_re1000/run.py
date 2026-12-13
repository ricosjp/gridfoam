"""Lid-driven cavity at Re = 1000 against Ghia, Ghia and Shin (1982).

The centerline samples are the Re = 1000 columns of Tables I (u) and
II (v) of that paper.  The mesh is 65x65.  Convection is central
(``Gauss linear``).

Run from the repository root:

    uv run python -m validations.flow.ghia_re1000.run
"""

from __future__ import annotations

from pathlib import Path

from validations.flow._ghia import check_cavity

_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "centerlines.png"
# y, u on the vertical centerline. x, v on the horizontal centerline.
_U = (
    (0.0000, 0.00000),
    (0.0547, -0.18109),
    (0.0625, -0.20196),
    (0.0703, -0.22220),
    (0.1016, -0.29730),
    (0.1719, -0.38289),
    (0.2813, -0.27805),
    (0.4531, -0.10648),
    (0.5000, -0.06080),
    (0.6172, 0.05702),
    (0.7344, 0.18719),
    (0.8516, 0.33304),
    (0.9531, 0.46604),
    (0.9609, 0.51117),
    (0.9688, 0.57492),
    (0.9766, 0.65928),
    (1.0000, 1.00000),
)
_V = (
    (0.0000, 0.00000),
    (0.0625, 0.27485),
    (0.0703, 0.29012),
    (0.0781, 0.30353),
    (0.0938, 0.32627),
    (0.1563, 0.37095),
    (0.2266, 0.33075),
    (0.2344, 0.32235),
    (0.5000, 0.02526),
    (0.8047, -0.31966),
    (0.8594, -0.42665),
    (0.9063, -0.51550),
    (0.9453, -0.39188),
    (0.9531, -0.33714),
    (0.9609, -0.27669),
    (0.9688, -0.21388),
    (1.0000, 0.00000),
)


def main() -> None:
    """Run SIMPLE and write the two centerline profiles."""
    # About 1.8x the converged error (~0.014).
    check_cavity(
        _CASE,
        _PLOT,
        cells=65,
        reynolds=1000,
        u_samples=_U,
        v_samples=_V,
        tolerance=0.025,
    )


if __name__ == "__main__":
    main()
