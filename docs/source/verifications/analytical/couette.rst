Plane Couette flow
==================

Path
  ``verifications/analytical/couette/``

Purpose
-------

Confirm that the viscous Laplacian with Dirichlet walls recovers the
exact linear Couette profile.  Fluent and STAR-CCM+ use the same check
in laminar verification suites.

Method
------

.. figure:: /_static/verifications/analytical_couette.svg
   :alt: Moving upper wall, stationary lower wall, and a separate analytical velocity profile.
   :align: center
   :width: 100%

   Left: wall motion and flow direction. Right: the analytical profile in the
   same velocity and position coordinates used in Results.

Solve

.. math::

   \frac{\mathrm{d}^2 u}{\mathrm{d} y^2} = 0
   \quad\text{on}\quad
   y \in [0, 1],

with :math:`u(0) = 0` and :math:`u(1) = 1`.  The exact solution is the
straight line :math:`u = y`.  The mesh is a one-cell-wide column with
``empty`` patches on the inactive faces.  Only the Laplacian of velocity
is solved (no pressure–velocity coupling).

Results
-------

.. figure:: /_static/verifications/analytical/couette/profile.png
   :alt: Numerical Couette profile against u = y
   :align: center
   :width: 70%

   Cell velocity against wall-normal coordinate.

How to read the figure
  Markers are cell values; the solid line is :math:`u = y`.

What good looks like
  On an orthogonal mesh the discrete Laplacian is exact for a linear
  field, so the markers should sit on the line to machine precision.
  A systematic bend means the boundary linearisation or the Laplacian
  coefficients are wrong.  The linear profile does not depend on the
  viscosity, so this case cannot detect a wrong viscosity; the
  Poiseuille and Stokes cases do.

Run::

    uv run python -m verifications.analytical.couette.run
