Backward-facing step
====================

Path
  ``validations/flow/backward_step/``

Purpose
-------

Validate separated laminar flow past a sudden expansion and the
reattachment length against the classical step-flow literature.

Benchmark origin
----------------

Armaly *et al.* (1983) measured the recirculation behind a
backward-facing step and showed that its length grows with
:math:`Re` in the laminar range.  For expansion ratio 2 the literature
(Armaly *et al.*; Erturk 2008) defines the Reynolds number with the mean
inlet speed and the downstream channel height :math:`H = 2h`, which
equals the hydraulic diameter :math:`2h` of the inlet channel.  The case
here has :math:`Re_H = 200`, where the lower-wall reattachment lies at
:math:`x_r/h = 4.95` (Katsoudas *et al.* 2025, Table 1).

Method
------

.. figure:: /_static/validations/flow_backward_step.svg
   :alt: Backward-facing step with recirculation, a reattachment-length marker and a separate schematic near-wall velocity sign change.
   :align: center
   :width: 100%

   Top: a sketch of the region near the step; :math:`L_r` runs from the step
   to reattachment. Bottom: the near-wall velocity changes from negative to
   positive at :math:`x_r`. The curve and reattachment location are
   schematic; Results plots the same sign change against the distance
   behind the step.

Expansion ratio 2, step height :math:`h = 1`, inlet channel height
:math:`h` with a parabolic profile of mean speed 1, downstream channel
height :math:`H = 2h`.  With :math:`\nu = 0.01`,

.. math::

   Re_H = \frac{U_{\mathrm{mean}} H}{\nu} = 200,
   \qquad
   Re_h = \frac{U_{\mathrm{mean}} h}{\nu} = 100.

The geometric step occupies :math:`x \le 2`.  The validation is
two-dimensional, with ``empty`` patches in the third direction.
Convection uses ``linearUpwind``; first-order upwind shortens the bubble
to :math:`x_r/h \approx 4.26` on this grid.

The script samples streamwise velocity in the lowest row of cells behind
the step; these centers lie above the no-slip wall, where the velocity
itself is zero.  The reattachment point is the last change from negative
to positive velocity along that row, interpolated linearly, and
:math:`x_r` is measured from the step.  The run fails when
:math:`x_r/h` lies outside :math:`\pm 10\,\%` of the reference.

Results
-------

.. figure:: /_static/validations/flow/backward_step/reattachment.png
   :alt: Streamwise velocity in the floor cells behind a laminar backward-facing step, with the literature reattachment and the acceptance band
   :align: center
   :width: 90%

   Floor velocity behind the step.  The dashed line is the literature
   reattachment :math:`x_r/h = 4.95`, the gray band the acceptance range
   and the dotted line the computed reattachment.

How to read the figure
  Negative floor velocity marks the reverse-flow region behind the
  step; the curve crosses zero at reattachment.  The horizontal
  coordinate is the distance behind the step over :math:`h`, as in
  :doc:`../turbulence/backward_step`.

What good looks like
  The computed reattachment, :math:`x_r/h \approx 4.91`, lies within
  1 % of the literature value, and residual control stops the run after
  about 300 SIMPLE iterations.  A much shorter bubble usually means
  excess numerical diffusion; a missing bubble, an incorrect inlet
  Reynolds number.

References
----------

* B. F. Armaly, F. Durst, J. C. F. Pereira and B. Schönung,
  *Experimental and theoretical investigation of backward-facing step
  flow*,
  Journal of Fluid Mechanics **127**, 473–496 (1983).
  https://doi.org/10.1017/S0022112083002839

* S. Katsoudas, A. Chrimatopoulos, E. Xenos and E. Tzirtzilakis,
  *A finite volume and Levenberg–Marquardt optimization framework for
  benchmarking MHD flows over backward-facing steps*, arXiv:2507.16509
  (2025).  https://arxiv.org/abs/2507.16509

* E. Erturk,
  *Numerical solutions of 2-D steady incompressible flow over a
  backward-facing step, Part I: High Reynolds number solutions*,
  Computers & Fluids **37**, 633–655 (2008).
  https://doi.org/10.1016/j.compfluid.2007.09.003

Run::

    uv run python -m validations.flow.backward_step.run
