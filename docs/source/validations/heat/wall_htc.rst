Wall heat-transfer coefficient
==============================

Path
  ``validations/heat/wall_htc/``

Purpose
-------

Confirm that ``externalWallHeatFluxTemperature`` in ``coefficient``
mode, with a large heat-transfer coefficient, recovers the same linear
temperature as an isothermal hot wall.

Benchmark origin
----------------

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

A very large :math:`h` drives the wall temperature to :math:`T_a`.
Heat-transfer verification suites use that Robin condition as a
stand-in for a prescribed wall temperature.  This page keeps the
conduction slab and changes only the hot wall, so the check isolates
that boundary condition.  It covers the single-region heat wall path.
Axis-projected IBM has no solid-region mesh, so multi-region conjugate
coupling is outside this case.

Method
------

.. figure:: /_static/validations/heat_wall_htc.svg
   :alt: Cold wall and a hot wall exchanging heat with an ambient, beside the large-coefficient limiting temperature profile.
   :align: center
   :width: 100%

   Left: the upper wall exchanges heat with the prescribed ambient through
   :math:`h`. Right: the large-:math:`h` limit used as the reference in
   Results; the finite-:math:`h` solution approaches this line.

Steady SIMPLE with ``properties.boussinesq`` enabled but
:math:`\beta = 0`, so buoyancy vanishes.  The cold wall is
:math:`T = 0`.  The hot wall is

* mode ``coefficient``
* :math:`h = 10^{6}`
* :math:`T_a = 1`

and the energy equation reduces to

.. math::

   \frac{\mathrm{d}^2 T}{\mathrm{d} y^2} = 0
   \quad\text{on}\quad
   y \in [0, 1].

As :math:`h` tends to infinity, the profile approaches :math:`T = y`.
At finite :math:`h`, the wall temperature is slightly below the ambient
temperature.  The large value used here makes the two cases look almost
identical on a temperature plot.  Velocity should remain zero.
Pressure uses ``fixedFluxPressure``; inactive faces are ``empty``.

Results
-------

.. figure:: /_static/validations/heat/wall_htc/profile.png
   :alt: HTC-wall temperature against T = y
   :align: center
   :width: 70%

   Cell temperature against wall-normal coordinate.

How to read the figure
  Markers are :math:`T` in cells; the solid line is :math:`T = y`.

What good looks like
  :math:`\max|T - y|` below :math:`10^{-3}` and vanishing velocity.
  The finite :math:`h` is large, so the accepted error is that
  tolerance.  A curved temperature means the mixed wall coefficients
  or ``alphaEff`` are wrong.  Non-zero velocity with :math:`\beta = 0`
  means an erroneous buoyancy source.

References
----------

* OpenFOAM ``externalWallHeatFluxTemperature``:
  https://develop.openfoam.com/Development/openfoam/-/blob/master/src/thermophysicalModels/basic/derivedFvPatchFields/externalWallHeatFluxTemperature/externalWallHeatFluxTemperatureFvPatchScalarField.H

Run::

    uv run python validations/heat/wall_htc/run.py
