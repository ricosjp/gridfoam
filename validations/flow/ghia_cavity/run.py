"""Lid-driven cavity at Re = 100 against Ghia, Ghia and Shin (1982).

The centerline samples are Tables I (u) and II (v) of that paper.  The
mesh is 41x41, coarser than Ghia's 129x129.

Run from the repository root:

    uv run python -m validations.flow.ghia_cavity.run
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
    (0.0547, -0.03717),
    (0.0625, -0.04192),
    (0.0703, -0.04775),
    (0.1016, -0.06434),
    (0.1719, -0.10150),
    (0.2813, -0.15662),
    (0.4531, -0.21090),
    (0.5000, -0.20581),
    (0.6172, -0.13641),
    (0.7344, 0.00332),
    (0.8516, 0.23151),
    (0.9531, 0.68717),
    (0.9609, 0.73722),
    (0.9688, 0.78871),
    (0.9766, 0.84123),
    (1.0000, 1.00000),
)
_V = (
    (0.0000, 0.00000),
    (0.0625, 0.09233),
    (0.0703, 0.10091),
    (0.0781, 0.10890),
    (0.0938, 0.12317),
    (0.1563, 0.16077),
    (0.2266, 0.17507),
    (0.2344, 0.17527),
    (0.5000, 0.05454),
    (0.8047, -0.24533),
    (0.8594, -0.22445),
    (0.9063, -0.16914),
    (0.9453, -0.10313),
    (0.9531, -0.08864),
    (0.9609, -0.07391),
    (0.9688, -0.05906),
    (1.0000, 0.00000),
)


def main() -> None:
    """Run SIMPLE and write the two centerline profiles."""
    # About 3x the converged error: Re = 50 (0.018) or Stokes flow fails.
    check_cavity(
        _CASE,
        _PLOT,
        cells=41,
        reynolds=100,
        u_samples=_U,
        v_samples=_V,
        tolerance=0.008,
    )


if __name__ == "__main__":
    main()
