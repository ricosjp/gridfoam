"""Incompressible turbulence and generalized-Newtonian closures.

Notes
-----
Package contents:

``state``
    ``TurbulenceState`` carried between corrections and its time archive.
``tensor``
    Batched 3 by 3 tensor algebra shared by the closures.
``closure``
    ``NutInputs``, the algebraic LES ``nut`` formulas and the molecular
    viscosity.
``models``
    ``TurbulenceModelInfo``: transported fields and term names a closure
    declares.
``transport``
    The closures themselves and their registry: OpenFOAM
    ``turbulence->correct`` for transported RAS equations and the
    algebraic ``nut`` refresh.
"""
