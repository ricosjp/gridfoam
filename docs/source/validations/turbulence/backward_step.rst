Turbulent backward-facing step
==============================

Path
  ``validations/turbulence/backward_step/``

Purpose
-------

Validate separated turbulent flow behind a sudden expansion: the length
of the recirculation bubble predicted by ``kOmegaSST`` and ``kEpsilon``
with wall functions, against the classical experiment.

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
roof at :math:`y = 9`.  The grid is uniform with :math:`h = H/6`, so the
first cell center lies near :math:`y^+ = 100`, in the range of the wall
functions.  The third direction is ``empty``.

The inlet at :math:`x = 0` carries 1/7-power boundary layers of thickness
:math:`1.5H` on the step top and on the roof around a uniform core of
speed 1, with 1 % turbulence intensity and a mixing length of
:math:`0.1H`.  Walls use ``kqRWallFunction``, ``nutkWallFunction`` and
``omegaWallFunction`` or ``epsilonWallFunction``.  The flow starts from
rest: the cells inside the step form a closed region, where an initial
velocity has no outflow and drives the pressure.

The reattachment point is the last change from negative to positive
streamwise velocity in the row of cells on the floor behind the step,
interpolated linearly.  The run fails when SST lies outside
:math:`\pm 10\,\%` of the experiment, or when :math:`k`–:math:`\varepsilon`
lies outside :math:`[0.6,\,1.15]` times it.

Results
-------

.. figure:: /_static/validations/turbulence/backward_step/reattachment.png
   :alt: Streamwise velocity in the floor cells behind a turbulent backward-facing step for k-omega SST and k-epsilon, with the measured reattachment band
   :align: center
   :width: 90%

   Floor velocity behind the step for both closures.  The gray band is
   the measured reattachment :math:`x_r/H = 6.26 \pm 0.10`; dotted lines
   mark the computed reattachment points.

How to read the figure
  The SST curve starts with a small positive corner eddy next to the
  step; both curves turn negative in the main bubble and cross zero at
  reattachment.

What good looks like
  SST reattaches at :math:`x_r/H \approx 5.94`, 5 % short of the
  experiment.  :math:`k`–:math:`\varepsilon` reattaches at
  :math:`x_r/H \approx 4.69`, about 25 % short, the known
  under-prediction of the standard model in adverse pressure gradients.
  Residual control stops both runs within about 190 SIMPLE iterations,
  about three minutes on a CPU.

References
----------

* D. M. Driver and H. L. Seegmiller,
  *Features of a reattaching turbulent shear layer in divergent channel
  flow*, AIAA Journal **23**, no. 2, 163–171 (1985).
  https://doi.org/10.2514/3.8890

* NASA Langley Turbulence Modeling Resource, 2D backward facing step
  (2DBFS):
  https://turbmodels.larc.nasa.gov/backstep_val.html

Run::

    uv run python -m validations.turbulence.backward_step.run
