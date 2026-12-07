Herschel–Bulkley / Bingham Poiseuille flow
==========================================

Path
  ``verifications/analytical/herschel_bulkley/``

Purpose
-------

Check yield-stress rheology: a rigid plug must appear where the
stress is below the yield value.

Method
------

.. figure:: /_static/verifications/analytical_herschel_bulkley.svg
   :alt: Bingham channel with a central plug and a separate analytical velocity profile.
   :align: center
   :width: 100%

   Left: sheared layers surround the shaded plug; velocity is scaled to fit
   the sketch. Right: the analytical profile using the same unnormalized
   :math:`u` and :math:`y` as Results.

Herschel–Bulkley with :math:`n = 1` reduces to a Bingham fluid,

.. math::

   \tau = \tau_0 + k\,|\dot{\gamma}|
   \quad\text{once}\quad
   |\tau| > \tau_0.

The case uses :math:`\tau_0 = 0.2`, :math:`k = 0.05`, :math:`G = 1`,
and a large unyielded viscosity :math:`\nu_0 = 1000`.
In the channel :math:`y \in [0, 1]` the stress is linear, so the plug
of constant velocity occupies :math:`|y - 1/2| \le \tau_0/G = 0.2`.

Results
-------

.. figure:: /_static/verifications/analytical/herschel_bulkley/profile.png
   :alt: Bingham channel profile with a central plug
   :align: center
   :width: 70%

   Numerical velocity against the analytical Bingham profile.

How to read the figure
  Shear zones near each wall meet a flat plug on
  :math:`|y - 1/2| \le 0.2`.

What good looks like
  The flat core and the sheared layers stay within :math:`0.05` of the
  analytical profile.  A fully rounded parabola means the yield stress
  is inactive.

Run::

    uv run python -m verifications.analytical.herschel_bulkley.run
