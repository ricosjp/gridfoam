Stokes' second problem
======================

Path
  ``verifications/analytical/stokes_second/``

Purpose
-------

Check unsteady viscous diffusion driven by an oscillating wall, where
both amplitude decay and phase lag must match the Stokes wave.

Benchmark origin
----------------

See :doc:`stokes_first`.  The wall velocity :math:`\cos(t)` produces an
exponentially damped travelling wave, so the comparison covers both
the decay and the phase.

Method
------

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

The interior is initialised on that wave so the comparison is not
dominated by a start-up transient. The computational column extends to
:math:`y=8`, where the same time-dependent exact wave supplies the upper
boundary value. Profiles are sampled at :math:`t=\pi/2, \pi, 3\pi/2`.

Results
-------

.. figure:: /_static/verifications/analytical/stokes_second/profiles.png
   :alt: Stokes second problem profiles versus the travelling wave
   :align: center
   :width: 80%

   Wall-normal profiles at the sampled times.

How to read the figure
  Oscillations decay with :math:`y` and shift in phase.  Compare both
  envelope and zero crossings to the analytical wave.

What good looks like
  Markers track the analytical curves.  Wrong :math:`k` (phase or
  decay) usually means an incorrect diffusivity or time discretisation.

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

Run::

    uv run python -m verifications.analytical.stokes_second.run
