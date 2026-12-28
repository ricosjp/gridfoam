Steady wall conduction
======================

With buoyancy disabled, the energy equation recovers a linear temperature profile to round-off.

Results
-------

.. csv-table::
   :file: /_static/verifications/analytical/conduction/profile.csv
   :header-rows: 1

.. figure:: /_static/verifications/analytical/conduction/profile.png
   :width: 100%
   :align: center
   :alt: Steady conduction temperature against T = y and signed error

   The hot and cold wall temperatures are prescribed. The right panel shows the signed difference.

Setup
-----

Steady SIMPLE with ``properties.boussinesq`` enabled but
:math:`\beta = 0`, so buoyancy vanishes.  Solve

.. math::

   \frac{\mathrm{d}^2 T}{\mathrm{d} y^2} = 0
   \quad\text{on}\quad
   y \in [0, 1],

with :math:`T(0) = 0` and :math:`T(1) = 1`.  The exact profile is
:math:`T = y`.  Require residual convergence and a maximum speed of at most 1e-8.  Pressure uses
``fixedFluxPressure``; inactive faces are ``empty``.

Both wall temperatures are prescribed with ``fixedValue``.  The
:doc:`wall_htc` case uses the same conduction domain but supplies an
ambient temperature and a heat-transfer coefficient at the hot wall;
that wall's temperature is then part of the solution.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m verifications.analytical.conduction.run

References
----------

* OpenFOAM ``laplacianFoam`` (same Laplace problem for a scalar):
  https://develop.openfoam.com/Development/openfoam/-/tree/master/applications/solvers/basic/laplacianFoam
