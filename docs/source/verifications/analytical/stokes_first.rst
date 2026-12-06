Stokes' first problem
=====================

Path
  ``verifications/analytical/stokes_first/``

Purpose
-------

Check unsteady viscous diffusion for an impulsively started plate,
a standard theory-guide case in commercial incompressible solvers.

Benchmark origin
----------------

Stokes (1851) derived the velocity above an impulsively started wall
and above an oscillating wall.  The first problem is an erfc profile;
the second is a damped travelling wave.  Either solution checks
unsteady viscous diffusion with no pressure–velocity coupling.

Method
------

.. figure:: /_static/verifications/analytical_stokes_first.svg
   :alt: An impulsively started lower wall and a finite column, beside reference profiles at the sampled times.
   :align: center
   :width: 100%

   Left: the wall motion and truncated computational column. Right: analytical
   profiles at :math:`t=0.02, 0.05, 0.1`, matching the result plot.

Solve

.. math::

   \frac{\partial u}{\partial t}
   = \nu \frac{\partial^2 u}{\partial y^2},

with :math:`u(0, t) = 1`, fluid at rest at infinity, and :math:`\nu = 1`.
The exact similarity solution is

.. math::

   u(y, t) = \mathrm{erfc}\!\left(\frac{y}{2\sqrt{\nu t}}\right).

The computational column is :math:`0\le y\le2`, initially at rest,
with :math:`u=0` imposed at its upper boundary. Profiles at
:math:`t=0.02, 0.05, 0.1` are compared to the semi-infinite reference
on one plot.

Results
-------

.. figure:: /_static/verifications/analytical/stokes_first/profiles.png
   :alt: Stokes first problem profiles versus erfc
   :align: center
   :width: 80%

   Wall-normal profiles at the sampled times.

How to read the figure
  Near the wall :math:`u \approx 1`; far away :math:`u \to 0`.  Later
  times penetrate farther into the fluid.

What good looks like
  Numerical points follow the erfc curves.  A too-thick layer means
  excess numerical diffusion or an incorrect time step treatment; a
  lag at the wall means the Dirichlet motion is not applied each step.

References
----------

* G. G. Stokes,
  *On the effect of the internal friction of fluids on the motion of
  pendulums*,
  Transactions of the Cambridge Philosophical Society **9**, 8–106
  (1851).
  No DOI is registered for the original Transactions printing; a public
  scan is available at
  https://archive.org/details/b22464074
  (ADS bibcode ``1851TCaPS...9....8S``:
  https://ui.adsabs.harvard.edu/abs/1851TCaPS...9....8S/abstract).

Run::

    uv run python -m verifications.analytical.stokes_first.run
