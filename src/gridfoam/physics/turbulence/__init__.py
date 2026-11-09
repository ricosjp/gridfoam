"""Incompressible turbulence and generalized-Newtonian closures.

Notes
-----
Package contents:

``state``
    ``TurbulenceState`` carried between corrections and its time archive.
``tensor``
    Batched 3 by 3 tensor algebra shared by the closures.
``closure``
    ``nut`` closures and the molecular viscosity they read.
``models``
    Setup metadata for each closure: transported fields and term names.
``transport``
    OpenFOAM ``turbulence->correct``: transported RAS equations and the
    algebraic LES ``nut`` refresh.
"""
