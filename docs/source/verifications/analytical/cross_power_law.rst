Cross-power-law Poiseuille flow
===============================

Path
  ``verifications/analytical/cross_power_law/``

Purpose
-------

Check OpenFOAM's Cross-power-law viscosity on a channel whose exact
profile can be integrated from the constitutive law.

Method
------

.. figure:: /_static/verifications/analytical_cross_power_law.svg
   :alt: Cross-power-law channel with a schematic velocity distribution and a separate integrated reference profile.
   :align: center
   :width: 100%

   Left: the channel and a velocity distribution scaled to fit the sketch.
   Right: the integrated reference profile using the same unnormalised
   :math:`u` and :math:`y` as Results.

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

Results
-------

.. figure:: /_static/verifications/analytical/cross_power_law/profile.png
   :alt: Cross-power-law channel profile versus integrated exact solution
   :align: center
   :width: 70%

   Numerical velocity against the integrated Cross-power-law profile.

How to read the figure
  These coefficients make the fluid shear-thickening
  (:math:`\nu_0 < \nu_\infty`).  In the core the shear rate is low and
  the viscosity is near :math:`\nu_0 = 0.01`; it rises towards the walls
  to about 0.5, far below :math:`\nu_\infty = 10`, because the wall
  shear rate is only about 1.

What good looks like
  The maximum pointwise gap is about :math:`4\times 10^{-3}` and must
  stay within :math:`0.01`.  Errors
  concentrated near the wall usually mean the strain-rate evaluation
  or the coefficients differ from the values above.

Run::

    uv run python -m verifications.analytical.cross_power_law.run
