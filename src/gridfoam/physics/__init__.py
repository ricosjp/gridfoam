"""Continuum models grouped by physical domain.

Each subpackage assembles (and often solves) the equations of one
domain from the physics-agnostic operators in :mod:`gridfoam.fv` and
the matrix assembly and solve lifecycle in :mod:`gridfoam.equation`.
Coupling algorithms import from here; this package must not depend on
``gridfoam.algorithm`` or on case-running orchestration.

Notes
-----
Package contents:

``flow``
    Incompressible momentum terms, viscous stress and laminar viscosity.
``turbulence``
    ``TurbulenceState``, ``nut`` closures and transported RAS models.
    Depends on ``flow`` for the molecular viscosity.
``heat``
    Boussinesq buoyancy (``buoyancy``), the temperature equation
    (``temperature``) and P1 radiation (``radiation``).

A new domain (species, multiphase, electromagnetics, ...) is a sibling
subpackage that depends only on the core layers and, where it couples,
on the domains it reads.  Import modules directly, for example
``gridfoam.physics.heat.radiation``; the package ``__init__`` files do
not re-export, so importing one module never loads a whole domain.
"""
