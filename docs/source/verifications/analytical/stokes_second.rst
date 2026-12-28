Stokes' second problem
======================

An oscillating wall drives a wave that decays and lags in phase with
distance from the wall.

Results
-------

.. figure:: /_static/verifications/analytical/stokes_second/profiles.png
   :alt: Stokes second problem profiles versus the traveling wave
   :align: center
   :width: 80%

   Wall-normal profiles at the sampled times.

Oscillations decay with :math:`y` and shift in phase.  Compare both
envelope and zero crossings to the analytical wave.

**Checks**

Markers track the analytical curves.  Wrong :math:`k` (phase or
decay) usually means an incorrect diffusivity or time discretization.
The maximum sampled absolute error must be at most 0.004.

Setup
-----

.. figure:: /_static/verifications/analytical_stokes_second.svg
   :alt: An oscillating lower wall and exact upper-boundary values, beside reference profiles at the sampled phases.
   :align: center
   :width: 100%

   Left: the oscillating wall and computational column. Right: analytical
   profiles at :math:`t=\pi/2, \pi, 3\pi/2`, matching the result plot.

Solve

.. math::

   \frac{\partial u}{\partial t}
   = \nu \frac{\partial^2 u}{\partial y^2},

with :math:`\nu = 1` and wall speed :math:`\cos(t)`.  The exact wave is

.. math::

   u(y, t)
   = \mathrm{e}^{-k y}\cos(t - k y),
   \qquad
   k = \sqrt{\tfrac{1}{2}}.

The interior is initialized on that wave so the comparison is not
dominated by a start-up transient. The computational column extends to
:math:`y=8`, where the same time-dependent exact wave supplies the upper
boundary value. Profiles are sampled at :math:`t=\pi/2, \pi, 3\pi/2`.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m verifications.analytical.stokes_second.run

References
----------

* G. G. Stokes,
  *On the effect of the internal friction of fluids on the motion of
  pendulums*,
  Transactions of the Cambridge Philosophical Society **9**, 8–106
  (1851).
  https://archive.org/details/b22464074
  (ADS:
  https://ui.adsabs.harvard.edu/abs/1851TCaPS...9....8S/abstract).
