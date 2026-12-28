Plane Couette flow
==================

A moving lid produces a linear velocity profile to round-off.

Results
-------

.. csv-table::
   :file: /_static/verifications/analytical/couette/profile.csv
   :header-rows: 1

.. figure:: /_static/verifications/analytical/couette/profile.png
   :width: 100%
   :align: center
   :alt: Numerical Couette profile against u = y and signed error

   The profile is independent of viscosity. Use :doc:`poiseuille` to check its magnitude. The right panel shows the signed difference.

Setup
-----

Solve

.. math::

   \frac{\mathrm{d}^2 u}{\mathrm{d} y^2} = 0
   \quad\text{on}\quad
   y \in [0, 1],

with :math:`u(0) = 0` and :math:`u(1) = 1`.  The exact solution is the
straight line :math:`u = y`.  The mesh is a one-cell-wide column with
``empty`` patches on the inactive faces.  Only the Laplacian of velocity
is solved (no pressure–velocity coupling).

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m verifications.analytical.couette.run
