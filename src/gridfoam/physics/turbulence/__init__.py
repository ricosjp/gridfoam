"""Incompressible turbulence and generalized-Newtonian closures.

Each closure is assembled from objects, not subclasses: an
``IEddyViscosity`` (the ``nut`` formula), an ``ITurbulenceModel`` and a
``TurbulenceClosure`` value that wires them. Transported RAS models solve
each field as a ``TurbulenceTransportEquation``.

Notes
-----
Package contents:

``interfaces``
    ``ITurbulenceModel``, the contract the coupling algorithm calls;
    ``IEddyViscosity`` and its ``NutInputs``; ``ISourceTerms``.
``state``
    ``TurbulenceState`` carried between corrections and its time archive.
``info``
    ``TurbulenceModelInfo``: transported fields, their dimensions and the
    term names a closure declares.
``eddy_viscosity``
    The algebraic LES ``nut`` formulas.
``delta``
    ``cube_root_vol_delta``, the LES/DES filter width.
``updater``
    ``EddyViscosityUpdater``: the ``nut`` refresh every model delegates to.
``equation``
    ``TurbulenceTransportEquation``.
``closure``
    ``TurbulenceClosure``: the factory value that wires one closure.
``registry``
    The table from configuration class to closure and the queries on it.
``factory``
    ``make_turbulence``. Callers keep the model and use its methods.
``algebraic``
    ``AlgebraicTurbulence`` and the laminar, generalized-Newtonian and LES
    closures.
``ras``
    Transported RAS closures, ``k_epsilon``, ``k_omega_sst`` and
    ``spalart_allmaras``.
``_kinematics``, ``_fields``, ``_wall``, ``_tensor``
    Velocity kinematics, bounding and helper fields, the wall treatment,
    and batched 3 by 3 tensor algebra.
"""
