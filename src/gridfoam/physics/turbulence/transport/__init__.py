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
``base``
    ``TurbulenceTransport``: case settings, ``nut`` refresh, momentum
    viscosity and ``ddt`` shared by every closure.
``algebraic``
    Laminar flow, disabled turbulence and algebraic LES.
``ras``
    Transported RAS / RANS closures, grouped into ``k_epsilon`` and
    ``spalart_allmaras`` by their transported variables.
``registry``
    The one table from configuration class to closure, and the queries
    on it (``model_info``, ``solves_transport``, ``turbulent_viscosity``).
``factory``
    ``make_turbulence``. Callers keep the model and use its methods.
``_assembly``
    Matrix assembly, wall pinning and boundary corrections.
"""
