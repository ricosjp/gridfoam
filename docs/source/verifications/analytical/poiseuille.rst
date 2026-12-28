Plane Poiseuille flow
=====================

A constant pressure gradient produces a parabolic velocity profile between stationary walls.

Results
-------

.. csv-table::
   :file: /_static/verifications/analytical/poiseuille/profile.csv
   :header-rows: 1

.. figure:: /_static/verifications/analytical/poiseuille/profile.png
   :width: 100%
   :align: center
   :alt: Numerical Poiseuille profile against the parabola and signed error

   The peak speed is 0.25. A shifted peak suggests checking the wall conditions. The right panel shows the signed difference.

Setup
-----

Solve

.. math::

   \nu \frac{\mathrm{d}^2 u}{\mathrm{d} y^2} = -G
   \quad\text{on}\quad
   y \in [0, 1],

with no-slip walls.  Taking :math:`\nu = 1` and :math:`G = 2` gives the
exact parabola :math:`u = y(1 - y)`.  As in Couette, the setup is a
1-D column with ``empty`` side patches.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m verifications.analytical.poiseuille.run
