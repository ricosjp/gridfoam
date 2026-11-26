Turbulent flat plate
====================

Path
  ``validations/turbulence/flat_plate/``

Purpose
-------

Compare the local skin friction of a zero-pressure-gradient turbulent
boundary layer, computed with ``kOmegaSST`` and wall functions, with
standard correlations.

Method
------

.. figure:: /_static/validations/turbulence_flat_plate.svg
   :alt: Turbulent stream over a plate along the domain floor, with a slip top and the skin friction sampled on strips.
   :align: center
   :width: 100%

   The plate is the floor of the domain. The skin friction is measured
   on 19 strips along it and compared with two correlations.

* Domain: :math:`[0, 2]\times[0, 0.5]`. The plate is the floor
  :math:`y = 0` and starts at the inlet; the top is a slip surface.
* Inflow: uniform :math:`U = 1` with 5 % turbulence intensity and an
  eddy-viscosity ratio of 100. With :math:`\nu = 10^{-6}`,
  :math:`\mathrm{Re}_x` reaches :math:`2\times10^6` at the outlet.
* Mesh: boxes along the plate are refined so that the first cell centre
  lies near :math:`y^+ = 65`, where the wall functions
  ``nutkWallFunction``, ``omegaWallFunction`` and ``kqRWallFunction``
  apply.
* Solver: ``kOmegaSST`` with SIMPLEC, converged to residuals of
  :math:`10^{-6}`.
* Measurement: :math:`C_f = \tau_w/(\tfrac12\rho U^2)` from the force
  integration over 19 strips of the plate, so it includes the
  wall-function viscosity on the wall faces.

Here the wall is a domain boundary; wall functions on an immersed wall
are checked in :doc:`../../verifications/consistency/wall_offset`.

The correlations for a turbulent plate are

.. math::

   C_f = \frac{0.455}{\ln^2(0.06\,\mathrm{Re}_x)}
   \quad\text{(White 2006, eq. 6-70)},\qquad
   C_f = 0.0592\,\mathrm{Re}_x^{-1/5}
   \quad\text{(1/7-power law, Schlichting)}.

Results
-------

.. figure:: /_static/validations/turbulence/flat_plate/skin_friction.png
   :alt: Skin friction against Reynolds number compared with two turbulent-plate correlations
   :align: center
   :width: 80%

   :math:`C_f` against :math:`\mathrm{Re}_x`; the judged range is shaded.

.. list-table:: Selected strips
   :header-rows: 1

   * - :math:`\mathrm{Re}_x`
     - :math:`C_f`
     - White
     - 1/7 law
     - First-cell :math:`y^+`
   * - :math:`2.5\times10^5`
     - 0.00490
     - 0.00492
     - 0.00493
     - 77
   * - :math:`5.5\times10^5`
     - 0.00415
     - 0.00420
     - 0.00421
     - 71
   * - :math:`9.5\times10^5`
     - 0.00381
     - 0.00379
     - 0.00377
     - 68
   * - :math:`1.95\times10^6`
     - 0.00343
     - 0.00334
     - 0.00327
     - 65

How to read the figure
  Over :math:`2\times10^5 \le \mathrm{Re}_x \le 2\times10^6` the computed
  :math:`C_f` stays within 3.7 % of the mean of the two correlations,
  which themselves differ by up to 4 %.

What good looks like
  The script fails if the case does not reach its residual control or
  :math:`C_f` departs from the mean of the correlations by more than 8 %
  anywhere in the judged range.

Notes
-----

Inflow turbulence
  With 1 % inflow turbulence and an eddy-viscosity ratio of 10,
  ``kOmegaSST`` stays close to the laminar (Blasius) friction up to
  :math:`\mathrm{Re}_x \approx 8\times10^5` and then turns turbulent on
  its own; downstream of that point it matches the correlations again.
  The model does not represent transition, so the inflow here is chosen
  to make the layer turbulent from near the leading edge.

References
----------

* F. M. White, *Viscous Fluid Flow*, 3rd ed., McGraw-Hill (2006),
  eq. (6-70).

* H. Schlichting and K. Gersten, *Boundary-Layer Theory*, 9th ed.,
  Springer (2017), turbulent flat plate with the 1/7-power law.
  https://doi.org/10.1007/978-3-662-52919-5

Run::

    uv run python validations/turbulence/flat_plate/run.py
