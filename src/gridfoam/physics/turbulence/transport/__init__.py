"""Incompressible turbulence transport, OpenFOAM ``turbulence->correct``.

The equations use constant density on a fixed grid, with an optional time
derivative. ``alpha`` and ``rho`` are one, and there is no ``fvOptions``
contribution. An epsilon wall function fixes the adjacent cell and
that matrix row, as OpenFOAM ``updateCoeffs`` and ``boundaryManipulate`` do.
``kEpsilon``, ``realizableKE`` and ``SpalartAllmaras`` are solved.
Algebraic LES models only refresh ``nut``.

Notes
-----
Package contents:

``interfaces``
    ``ITurbulenceModel``.
``algebraic``
    Laminar flow, disabled turbulence and algebraic LES.
``factory``
    ``make_turbulence``. Callers keep the model and use its methods.
``assembly``
    Matrix assembly, wall pinning, nut refresh and the viscosity kept
    until correction.
``ras``
    Transported RAS / RANS equations, grouped into ``k_epsilon`` and
    ``spalart_allmaras`` by their transported variables.
"""
