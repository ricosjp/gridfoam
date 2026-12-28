Cross-power-law Poiseuille flow
===============================

For these coefficients, viscosity increases with shear rate towards the walls.

Results
-------

.. csv-table::
   :file: /_static/verifications/analytical/cross_power_law/profile.csv
   :header-rows: 1

.. figure:: /_static/verifications/analytical/cross_power_law/profile.png
   :width: 100%
   :align: center
   :alt: Cross-power-law channel profile versus integrated exact solution and signed error

   The reference comes from integrating the constitutive law. The right panel shows the signed difference.

Setup
-----

Viscosity follows the ``nonNewtonianIcoFoam/offsetCylinder`` model,

.. math::

   \nu
   = \frac{\nu_0 - \nu_\infty}{1 + (m\,|\dot{\gamma}|)^n}
   + \nu_\infty,

with :math:`\nu_0 = 0.01`, :math:`\nu_\infty = 10`, :math:`m = 0.4`,
:math:`n = 3`, and pressure gradient :math:`G = 1`.  In fully developed
channel flow the shear stress varies linearly with :math:`y`, so
inverting the constitutive relation and integrating once yields the
exact speed.
The cylinder tutorial itself has no analytical profile; the channel
reduction does.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m verifications.analytical.cross_power_law.run
