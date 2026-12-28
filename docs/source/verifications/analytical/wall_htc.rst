Wall heat-transfer coefficient
==============================

The wall temperature follows from the ambient temperature and the film coefficient.

Results
-------

.. csv-table::
   :file: /_static/verifications/analytical/wall_htc/profile.csv
   :header-rows: 1

.. figure:: /_static/verifications/analytical/wall_htc/profile.png
   :width: 100%
   :align: center
   :alt: HTC-wall temperature against the exact profile T = 2y/3 and signed error

   The upper wall reaches two thirds of the ambient temperature. The right panel shows the signed difference.

Setup
-----

Steady SIMPLE with ``properties.boussinesq`` enabled but
:math:`\beta = 0`, so buoyancy vanishes.  The cold wall is
:math:`T = 0`.  The hot wall is

* mode ``coefficient``
* :math:`h = 2000` with ``rhoCpRef`` :math:`= 1000`, so :math:`h_k = 2`
* :math:`T_a = 1`

and the energy equation reduces to

.. math::

   \frac{\mathrm{d}^2 T}{\mathrm{d} y^2} = 0
   \quad\text{on}\quad
   y \in [0, 1].

With :math:`\kappa = \nu/Pr = 1` and :math:`L = 1` the exact solution is
:math:`T = \tfrac23 y`.  Finite volumes reproduce a linear profile
exactly, so the check is to round-off: a wrong :math:`h`, a wrong
conductivity, or ``rhoCpRef`` applied the wrong way moves :math:`T_w`.
Require residual convergence and a maximum speed of at most 1e-8.
Pressure uses ``fixedFluxPressure``; inactive faces are ``empty``.

OpenFOAM's ``externalWallHeatFluxTemperature`` boundary condition, in
``coefficient`` mode, sets the outward wall heat flux from the wall
temperature :math:`T_w`, ambient temperature :math:`T_a`, and
heat-transfer coefficient :math:`h`:

.. math::

   q_{\mathrm{out}} = h (T_w - T_a).

Here :math:`T_a = 1` is the temperature outside the domain, while
:math:`T_w` is solved from the heat balance.  In :doc:`conduction`,
the hot-wall temperature itself is fixed at 1.  Both cases solve steady
conduction inside the domain; this case additionally checks heat exchange
across the hot boundary.  Heat enters the domain when :math:`T_w < T_a`,
so :math:`q_{\mathrm{out}}` is negative.

In the kinematic temperature equation the coefficient enters as
:math:`h_k = h/(\rho c_p)_{\mathrm{ref}}`.  For a slab of thickness
:math:`L` with conductivity :math:`\kappa = \nu/Pr`, the heat balance of
this Robin condition gives a straight profile whose wall temperature

.. math::

   T_w = \frac{h_k}{h_k + \kappa/L}\,T_a

lies between the cold wall and the ambient.  This page keeps the
conduction slab and changes only the hot wall, so the check isolates
that boundary condition.  It covers the single-region heat wall path.
Axis-projected IBM has no solid-region mesh, so multi-region conjugate
coupling is outside this case.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m verifications.analytical.wall_htc.run

References
----------

* OpenFOAM ``externalWallHeatFluxTemperature``:
  https://develop.openfoam.com/Development/openfoam/-/blob/master/src/thermophysicalModels/basic/derivedFvPatchFields/externalWallHeatFluxTemperature/externalWallHeatFluxTemperatureFvPatchScalarField.H
