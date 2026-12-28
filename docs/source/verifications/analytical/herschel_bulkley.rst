Herschel–Bulkley / Bingham Poiseuille flow
==========================================

Yield stress creates a flat plug between two sheared layers.

Results
-------

.. csv-table::
   :file: /_static/verifications/analytical/herschel_bulkley/profile.csv
   :header-rows: 1

.. figure:: /_static/verifications/analytical/herschel_bulkley/profile.png
   :width: 100%
   :align: center
   :alt: Bingham channel profile with a central plug and signed error

   A rounded core would suggest that the yield stress has no effect. The right panel shows the signed difference.

Setup
-----

Herschel–Bulkley with :math:`n = 1` reduces to a Bingham fluid,

.. math::

   \tau = \tau_0 + k\,|\dot{\gamma}|
   \quad\text{once}\quad
   |\tau| > \tau_0.

The case uses :math:`\tau_0 = 0.2`, :math:`k = 0.05`, :math:`G = 1`,
and a large unyielded viscosity :math:`\nu_0 = 1000`.
In the channel :math:`y \in [0, 1]` the stress is linear, so the plug
of constant velocity occupies :math:`|y - 1/2| \le \tau_0/G = 0.2`.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m verifications.analytical.herschel_bulkley.run
