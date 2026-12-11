Turbulent backward-facing step
==============================

Path
  ``validations/turbulence/backward_step/``

Purpose
-------

Validate separated turbulent flow behind a sudden expansion: the length
of the recirculation bubble and the floor skin-friction profile predicted
by ``kOmegaSST``, ``realizableKE`` and ``kEpsilon`` with wall functions,
against the classical experiment.

Benchmark origin
----------------

Driver and Seegmiller (1985) measured the flow over a backward-facing step
of height :math:`H` in a channel whose height grows from :math:`8H` to
:math:`9H` (expansion ratio 1.125), at :math:`Re_H = U_{\mathrm{ref}}H/\nu
\approx 36\,000`.  The boundary layer approaching the step is turbulent
and about :math:`1.5H` thick.  The flow reattaches at
:math:`x_r/H = 6.26 \pm 0.10` behind the step.  The case is a standard
RANS benchmark (NASA Turbulence Modeling Resource, 2DBFS): standard
:math:`k`–:math:`\varepsilon` reattaches too early, while SST is close
to the experiment.

Method
------

.. figure:: /_static/validations/turbulence_backward_step.svg
   :alt: Channel widening behind a step, turbulent inflow layers, and the recirculation bubble ending at the reattachment length.
   :align: center
   :width: 100%

   Horizontal distances are compressed. The flow separates at the step
   corner and reattaches on the floor at :math:`x_r`, the quantity
   compared with the experiment.

The step height is :math:`H = 1`, :math:`U_{\mathrm{ref}} = 1` and
:math:`\nu = 1/36\,000`.  The step is an STL box occupying
:math:`x \le 4,\ y \le 1`; the channel runs to :math:`x = 34` with the
roof at :math:`y = 9`.  The background grid has :math:`h = H/6`, and a
level-1 refinement box covers the step and recirculation zone
(:math:`x \le 18,\ y \le 3`) at :math:`h = H/12`, placing the first
floor cell center behind the step near median
:math:`y^+ \approx 30\text{–}35` in the wall-function range with
``corrected`` non-orthogonal discretization across the 2:1 faces.  The
third direction is ``empty``.

The inlet at :math:`x = 0` carries 1/7-power boundary layers of thickness
:math:`1.5H` on the step top and on the roof around a uniform core of
speed 1, with 1 % turbulence intensity and a mixing length of
:math:`0.1H`.  Walls use ``kqRWallFunction``, ``nutkWallFunction`` and
``omegaWallFunction`` or ``epsilonWallFunction``.  The flow starts from
rest: the cells inside the step form a closed region, where an initial
velocity has no outflow and drives the pressure.

The reattachment point is the last change from negative to positive
streamwise velocity in the row of cells on the floor behind the step,
interpolated linearly, and the floor skin-friction profile
:math:`C_f(x)` is compared against the 11 Driver and Seegmiller
measurement stations in :math:`0 < x/H \le 14` (NASA TMR
``cf.exp.dat``).  All three runs must reach residual control.  The run
fails when SST lies outside :math:`\pm 10\,\%` of the measured
:math:`x_r/H` or exceeds :math:`4.0 \times 10^{-4}` mean absolute error
in :math:`C_f`, when ``realizableKE`` lies outside :math:`\pm 20\,\%` of
the measured :math:`x_r/H` or does not lengthen the bubble relative to
``kEpsilon``, or when :math:`k`–:math:`\varepsilon` lies outside
:math:`[0.6,\,1.15]` times it.

Results
-------

.. figure:: /_static/validations/turbulence/backward_step/reattachment.png
   :alt: Floor velocity and skin-friction coefficient behind a turbulent backward-facing step for k-omega SST, realizable k-epsilon and k-epsilon, with the measured reattachment band and Driver and Seegmiller Cf data
   :align: center
   :width: 100%

   Left: floor-cell streamwise velocity behind the step.  Right: local
   floor skin-friction coefficient :math:`C_f \times 10^3` against the
   Driver and Seegmiller measurements (markers with experimental error
   bars).  The gray band is the measured reattachment
   :math:`x_r/H = 6.26 \pm 0.10`; dotted lines mark the computed
   reattachment points.

How to read the figure
  Every closure captures the small positive corner eddy next to the step,
  turns negative in the main recirculation bubble, crosses zero at
  reattachment, and recovers toward the downstream :math:`C_f`
  measurements.

What good looks like
  SST reattaches at :math:`x_r/H \approx 6.08` (3 % short of the
  experiment), matches the experimental minimum :math:`C_f`
  (:math:`-1.04 \times 10^{-3}` vs. :math:`-1.02 \pm 0.16 \times 10^{-3}`),
  and has a mean absolute :math:`C_f` error of :math:`2.66 \times 10^{-4}`.
  ``realizableKE`` reduces eddy viscosity in the shear layer via its
  strain-dependent :math:`C_\mu`, lengthening the bubble over standard
  :math:`k`–:math:`\varepsilon` to :math:`x_r/H \approx 7.33` (+17 %
  with wall functions and the 1/7-power inlet here; :math:`C_f` MAE
  :math:`2.57 \times 10^{-4}`).  Standard :math:`k`–:math:`\varepsilon`
  reattaches early at :math:`x_r/H \approx 5.32` (-15 %, :math:`C_f` MAE
  :math:`3.46 \times 10^{-4}`), the known under-prediction of the
  standard model in adverse pressure gradients.  Residual control stops
  each run in roughly 250–360 SIMPLE iterations.

References
----------

* D. M. Driver and H. L. Seegmiller,
  *Features of a reattaching turbulent shear layer in divergent channel
  flow*, AIAA Journal **23**, no. 2, 163–171 (1985).
  https://doi.org/10.2514/3.8890

* NASA Langley Turbulence Modeling Resource, 2D backward facing step
  (2DBFS):
  https://tmbwg.github.io/turbmodels/backstep_val.html

Run::

    uv run python -m validations.turbulence.backward_step.run
