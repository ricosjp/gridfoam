Kovasznay flow
==============

Path
  ``verifications/analytical/kovasznay/``

Purpose
-------

Demonstrate spatial accuracy of the steady Navier–Stokes discretisation
against an exact solution with non-trivial convection and viscosity.

Benchmark origin
----------------

Kovasznay (1948) constructed an exact two-dimensional solution of the
Navier–Stokes equations that is periodic in one direction and can be
interpreted as the laminar wake behind a grid of rods.  The intent was
physical—to describe the decay of such wakes—not to invent a CFD test.
Because the closed-form field satisfies the full nonlinear equations at
finite Reynolds number, later numerical analysts adopted it as a
manufactured / exact verification case: any consistent second-order
scheme should recover the field under mesh refinement with the expected
order.

Method
------

.. figure:: /_static/verifications/analytical_kovasznay.svg
   :alt: Exact Kovasznay velocity streamlines on the rectangular computational domain.
   :align: center
   :width: 45%

   Streamlines of the exact velocity field, which also supplies the boundary
   values and reference solution.

At :math:`Re = 40`, with

.. math::

   \lambda
   = \frac{Re}{2}
   - \sqrt{\left(\frac{Re}{2}\right)^2 + 4\pi^2},

the exact field is

.. math::

   \begin{aligned}
   u &= 1 - \mathrm{e}^{\lambda x}\cos(2\pi y), \\
   v &= \frac{\lambda}{2\pi}\,\mathrm{e}^{\lambda x}\sin(2\pi y).
   \end{aligned}

The domain is :math:`[-0.5, 1]\times[-0.5, 1.5]`.  Boundary velocities
are set to the exact field.  Three meshes
:math:`(12\times 16)`, :math:`(24\times 32)`, :math:`(48\times 64)` are
solved; the velocity :math:`L^2` error is plotted against mesh size.

Results
-------

.. figure:: /_static/verifications/analytical/kovasznay/profile.png
   :alt: Kovasznay velocity profile on the finest mesh
   :align: center
   :width: 80%

   Sample of the numerical velocity on the finest mesh against the
   exact profile.

.. figure:: /_static/verifications/analytical/kovasznay/convergence.png
   :alt: L2 error versus mesh size for Kovasznay flow
   :align: center
   :width: 70%

   Velocity :math:`L^2` error versus mesh spacing, with a slope-2
   reference.

How to read the figures
  The profile plot should overlie the exact curve.  On the convergence
  plot, each refinement should drop the error; a slope near 2 is the
  expected order for this second-order discretisation on smooth data.

What good looks like
  Every mesh reaches its residual control.  On the finest mesh,
  :math:`48\times 64`, the velocity :math:`L^2` error is about
  :math:`3\times 10^{-3}` and must be at most :math:`10^{-2}`.  The order
  measured from :math:`24\times 32` to that mesh is about 2.1 and must
  be at least 1.7.  An error that stops
  falling under refinement means the discrete equations disagree with
  the exact field, for example through the wrong viscosity or a missing
  convection term.

References
----------

* L. I. G. Kovasznay,
  *Laminar flow behind a two-dimensional grid*,
  Mathematical Proceedings of the Cambridge Philosophical Society
  **44**, 58–62 (1948).
  https://doi.org/10.1017/S0305004100023999

Run::

    uv run python verifications/analytical/kovasznay/run.py
