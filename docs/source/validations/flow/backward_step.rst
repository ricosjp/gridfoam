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
backward-facing step and showed that its length varies with
:math:`Re`.  Erturk (2008) gives a reattachment near :math:`2.9` step
heights for the laminar case used here: :math:`Re_h = 100` and
expansion ratio 2.

Method
------

.. figure:: /_static/validations/flow_backward_step.svg
   :alt: Backward-facing step with recirculation, a reattachment-length marker and a separate schematic near-wall velocity sign change.
   :align: center
   :width: 100%

   Top: a sketch of the region near the step; :math:`L_r` runs from the step
   to reattachment. Bottom: the near-wall velocity changes from negative to
   positive at :math:`x_r`. The horizontal coordinate is :math:`x`, as in
   Results; the curve and reattachment location are schematic.

Expansion ratio 2, step height :math:`h = 1`, inlet channel height 1
with a parabolic profile of mean speed 1.  With :math:`\nu = 0.01`,

.. math::

   Re_h = \frac{U_{\mathrm{mean}} h}{\nu} = 100.

The geometric step occupies :math:`x \le 2`.  The validation is
two-dimensional, with ``empty`` patches in the third direction.
The script samples streamwise velocity at the lowest cell center in
each downstream column.  These samples are above the no-slip wall,
where the velocity itself is zero.

After finding negative velocity, the script takes the first non-negative
sample as an estimate of the reattachment position :math:`x_r`.  The
distance from the step is :math:`L_r = x_r - 2`.  The run fails when
:math:`L_r/h` lies outside :math:`[1.5,\,6]`.  Erturk's value,
about :math:`2.9\,h`, lies inside that interval.

Results
-------

.. figure:: /_static/validations/flow/backward_step/reattachment.png
   :alt: Streamwise velocity at cell centers nearest the lower wall after a backward-facing step
   :align: center
   :width: 90%

   Streamwise velocity at cell centers nearest the bottom wall downstream
   of the step.

How to read the figure
  Negative near-wall velocity marks the reverse-flow region behind the
  step.  Its return to non-negative values estimates reattachment.
  The horizontal coordinate is :math:`x`; subtract the step position
  :math:`x = 2` to obtain the reattachment length.

What good looks like
  A clear reverse-flow pocket whose return to non-negative velocity
  gives :math:`1.5 \le L_r/h \le 6`.  A missing recirculation usually
  means excess diffusion or an incorrect inlet Reynolds number.

References
----------

* B. F. Armaly, F. Durst, J. C. F. Pereira and B. Schönung,
  *Experimental and theoretical investigation of backward-facing step
  flow*,
  Journal of Fluid Mechanics **127**, 473–496 (1983).
  https://doi.org/10.1017/S0022112083002839

* E. Erturk,
  *Numerical solutions of 2-D steady incompressible flow over a
  backward-facing step, Part I: High Reynolds number solutions*,
  Computers & Fluids **37**, 633–655 (2008).
  https://doi.org/10.1016/j.compfluid.2007.09.003

Run::

    uv run python validations/flow/backward_step/run.py
