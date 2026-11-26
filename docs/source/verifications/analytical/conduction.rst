Steady wall conduction
======================

Path
  ``verifications/analytical/conduction/``

Purpose
-------

Confirm that the Boussinesq energy equation reduces to Laplace's
equation when expansion is switched off, and that isothermal walls
recover the exact linear temperature.

Benchmark origin
----------------

Planar conduction between two isothermal walls is a standard
*manufactured* check in commercial CFD verification manuals (Fluent,
STAR-CCM+) and in OpenFOAM's scalar Laplacian tutorials
(``laplacianFoam``).  The intent is not a research benchmark with a
named author, but a minimal test that the energy (or scalar) diffusion
operator and Dirichlet assembly cannot hide behind a coupled flow
error.  With :math:`\beta = 0` the buoyantBoussinesq path must collapse
to the same problem.

Method
------

.. figure:: /_static/verifications/analytical_conduction.svg
   :alt: Fixed hot and cold walls with heat-flow arrows and the separate linear reference temperature.
   :align: center
   :width: 100%

   Left: heat flows from the hot wall to the cold wall. Right: the exact
   temperature profile in the same :math:`T,y` coordinates used in Results.

Steady SIMPLE with ``properties.boussinesq`` enabled but
:math:`\beta = 0`, so buoyancy vanishes.  Solve

.. math::

   \frac{\mathrm{d}^2 T}{\mathrm{d} y^2} = 0
   \quad\text{on}\quad
   y \in [0, 1],

with :math:`T(0) = 0` and :math:`T(1) = 1`.  The exact profile is
:math:`T = y`.  Velocity should remain zero.  Pressure uses
``fixedFluxPressure``; inactive faces are ``empty``.

Both wall temperatures are prescribed with ``fixedValue``.  The
:doc:`wall_htc` case uses the same conduction domain but supplies an
ambient temperature and a heat-transfer coefficient at the hot wall;
that wall's temperature is then part of the solution.

Results
-------

.. figure:: /_static/verifications/analytical/conduction/profile.png
   :alt: Steady conduction temperature against T = y
   :align: center
   :width: 70%

   Cell temperature against wall-normal coordinate.

How to read the figure
  Markers are :math:`T` in cells; the solid line is :math:`T = y`.

What good looks like
  Machine-precision agreement and vanishing velocity.  A curved
  temperature means residual convection or a non-uniform ``alphaEff``;
  a uniform error in ``alphaEff`` keeps the line straight between two
  fixed temperatures and is not visible here (see :doc:`wall_htc`,
  whose finite wall coefficient is sensitive to it).
  Non-zero velocity with :math:`\beta = 0` means an erroneous buoyancy
  source.

References
----------

* OpenFOAM ``laplacianFoam`` (same Laplace problem for a scalar):
  https://develop.openfoam.com/Development/openfoam/-/tree/master/applications/solvers/basic/laplacianFoam

Run::

    uv run python verifications/analytical/conduction/run.py
