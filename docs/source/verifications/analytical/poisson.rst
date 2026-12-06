Poisson equation
================

Path
  ``verifications/analytical/poisson/``

Purpose
-------

Verify the scalar Laplacian and Dirichlet boundary assembly on a
manufactured 2-D solution.

Method
------

.. figure:: /_static/verifications/analytical_poisson.svg
   :alt: Contours of the manufactured Poisson solution with a horizontal cut and its separate reference profile.
   :align: center
   :width: 100%

   Left: contours of the manufactured solution and the cut at :math:`y=0.5`.
   Right: the analytical profile on that cut.

On the unit square solve

.. math::

   -\nabla^2 \psi
   = 2\pi^2 \sin(\pi x)\sin(\pi y),
   \qquad
   \psi = 0 \text{ on }\partial\Omega.

The exact field is :math:`\psi = \sin(\pi x)\sin(\pi y)`.  The plot is
the cut :math:`y = 0.5`.

Results
-------

.. figure:: /_static/verifications/analytical/poisson/centreline.png
   :alt: Centreline Poisson solution against the sine profile
   :align: center
   :width: 80%

   Centreline :math:`y = 0.5` compared with the exact sine.

How to read the figure
  The analytical curve peaks at :math:`1` at :math:`x = 0.5` and is zero
  at the walls.

What good looks like
  On a moderate Cartesian mesh the discrete solution should track the
  sine closely.  Large phase error or a depressed peak points to a
  wrong right-hand side scaling or Laplacian sign.

Run::

    uv run python -m verifications.analytical.poisson.run
