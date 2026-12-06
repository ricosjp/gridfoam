Plane Poiseuille flow
=====================

Path
  ``verifications/analytical/poiseuille/``

Purpose
-------

Check that a constant body force (pressure gradient) plus the viscous
Laplacian produce the classical parabolic channel profile.

Method
------

.. figure:: /_static/verifications/analytical_poiseuille.svg
   :alt: A driven channel with a schematic velocity distribution, beside the analytical velocity profile.
   :align: center
   :width: 100%

   Left: the driven channel, with velocity arrows and a profile scaled to fit
   the sketch. Right: the analytical profile using the same unnormalised
   :math:`u` and :math:`y` as Results.

Solve

.. math::

   \nu \frac{\mathrm{d}^2 u}{\mathrm{d} y^2} = -G
   \quad\text{on}\quad
   y \in [0, 1],

with no-slip walls.  Taking :math:`\nu = 1` and :math:`G = 2` gives the
exact parabola :math:`u = y(1 - y)`.  As in Couette, the setup is a
1-D column with ``empty`` side patches.

Results
-------

.. figure:: /_static/verifications/analytical/poiseuille/profile.png
   :alt: Numerical Poiseuille profile against the parabola
   :align: center
   :width: 70%

   Cell velocity against the analytical parabola.

How to read the figure
  The solid curve is :math:`y(1 - y)`; markers are the numerical cells.
  Peak speed at mid-channel should be :math:`1/4`.

What good looks like
  Markers lie on the parabola.  A flatter or shifted peak usually means
  the source term or wall Dirichlet handling is inconsistent with the
  Laplacian.

Run::

    uv run python -m verifications.analytical.poiseuille.run
