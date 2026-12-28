Poisson equation
================

The manufactured sine solution peaks at the center of the square.

Results
-------

.. csv-table::
   :file: /_static/verifications/analytical/poisson/centerline.csv
   :header-rows: 1

.. figure:: /_static/verifications/analytical/poisson/centerline.png
   :width: 100%
   :align: center
   :alt: Centerline Poisson solution against the sine profile and signed error

   The error shown here is sampled only on the horizontal centerline. The right panel shows the signed difference.

Setup
-----

On the unit square solve

.. math::

   -\nabla^2 \psi
   = 2\pi^2 \sin(\pi x)\sin(\pi y),
   \qquad
   \psi = 0 \text{ on }\partial\Omega.

The exact field is :math:`\psi = \sin(\pi x)\sin(\pi y)`.  The plot is
the cut :math:`y = 0.5`.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m verifications.analytical.poisson.run
