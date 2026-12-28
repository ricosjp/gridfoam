Power-law Poiseuille flow
=========================

A shear-thinning fluid produces a flatter core than a Newtonian fluid.

Results
-------

.. csv-table::
   :file: /_static/verifications/analytical/power_law/profile.csv
   :header-rows: 1

.. figure:: /_static/verifications/analytical/power_law/profile.png
   :width: 100%
   :align: center
   :alt: Power-law channel profile versus analytical solution and signed error

   Check the strain-rate dependence of viscosity if the profile looks parabolic. The right panel shows the signed difference.

Setup
-----

Viscosity is

.. math::

   \nu = k\,|\dot{\gamma}|^{n-1}

on :math:`y \in [0, 1]`, with no-slip walls and a constant pressure
gradient.  The case uses :math:`n = 0.5`, :math:`k = 0.2`, and
:math:`G = 1`.  The exact speed is

.. math::

   u
   = \frac{n}{n+1}
   \left(\frac{G}{k}\right)^{1/n}
   \left(
     h^{(n+1)/n} - |y - h|^{(n+1)/n}
   \right),

with :math:`h = 1/2`.  The script solves the 1-D momentum balance with
the power-law transport model.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m verifications.analytical.power_law.run
