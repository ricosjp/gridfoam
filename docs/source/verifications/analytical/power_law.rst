Power-law Poiseuille flow
=========================

Path
  ``verifications/analytical/power_law/``

Purpose
-------

Verify the generalised-Newtonian viscosity assembly for a power-law
fluid against the exact channel profile used in commercial rheology
checks.

Method
------

.. figure:: /_static/verifications/analytical_power_law.svg
   :alt: Power-law channel with a schematic velocity distribution and a separate analytical profile.
   :align: center
   :width: 100%

   Left: the channel and a velocity distribution scaled to fit the sketch.
   Right: the analytical profile using the same unnormalised :math:`u` and
   :math:`y` as Results.

Viscosity is

.. math::

   \nu = k\,|\dot{\gamma}|^{n-1}

on :math:`y \in [0, 1]`, with no-slip walls and a constant pressure
gradient.  The case uses :math:`n = 0.5`, :math:`k = 0.2`, and
:math:`G = 1`.  The exact speed is

.. math::

   u
   = \frac{n}{n+1}
   \left(\frac{G}{k}\right)^{1/n}
   \left(
     h^{(n+1)/n} - |y - h|^{(n+1)/n}
   \right),

with :math:`h = 1/2`.  The script solves the 1-D momentum balance with
the power-law transport model.

Results
-------

.. figure:: /_static/verifications/analytical/power_law/profile.png
   :alt: Power-law channel profile versus analytical solution
   :align: center
   :width: 70%

   Numerical velocity against the analytical power-law profile.

How to read the figure
  With :math:`n = 0.5` the fluid is shear-thinning, so the core is
  flatter than a Newtonian parabola at the same wall stress.

What good looks like
  Every marker stays within :math:`0.02` of the analytical curve.  A
  Newtonian-looking parabola means the strain-rate viscosity was not
  updated, or the coefficients differ from :math:`n = 0.5` and
  :math:`k = 0.2`.

Run::

    uv run python verifications/analytical/power_law/run.py
