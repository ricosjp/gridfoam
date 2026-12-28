Blasius flat plate
==================

Path
  ``validations/flow/blasius/``

Purpose
-------

Check developing laminar boundary-layer growth against the classical
Blasius similarity solution, using Howarth's tabulated profile as the
numerical reference.

Benchmark origin
----------------

Blasius reduced the steady laminar flat-plate boundary layer to an ODE
in the similarity variable :math:`\eta`.  Howarth (1938) tabulated
:math:`f'(\eta)`.  This page compares :math:`u/U` with that table.

Method
------

.. figure:: /_static/validations/flow_blasius.svg
   :alt: Growing flat-plate boundary layer with a sampling section, beside the reference velocity profile in similarity coordinates.
   :align: center
   :width: 100%

   Left: the green curve marks :math:`\delta_{99}(x)` and the purple line
   selects the section near :math:`x=0.6`; the vertical scale is enlarged.
   Right: the reference profile in the same :math:`u/U_\infty` and
   :math:`\eta` coordinates used in Results.

A flat plate at :math:`Re_L = 10^4` is solved with steady SIMPLE.  At
the station nearest :math:`x = 0.6`, the similarity coordinate

.. math::

   \eta = y \sqrt{\frac{U}{\nu x}}

is formed and the profile :math:`u/U` is compared to Howarth's table.
Inlet velocity is uniform. The lower boundary is slip for :math:`x<0`
and no-slip on the plate for :math:`x\ge0`.

The green curve in the sketch is the 99% thickness
:math:`\delta_{99}(x)`, the wall distance at which
:math:`u = 0.99\,U_\infty`.

Results
-------

.. figure:: /_static/validations/flow/blasius/profile.png
   :alt: Blasius profile against Howarth table
   :align: center
   :width: 70%

   :math:`u/U` versus :math:`\eta` at the sample station.

How to read the figure
  The wall is :math:`\eta = 0` with :math:`u/U = 0`; the free stream is
  approached as :math:`\eta` increases.  The reference curve is
  Howarth's tabulated :math:`f'`.

What good looks like
  At :math:`0 < \eta \leq 5` the mean absolute gap at the tabulated
  points is 0.0150 (limit 0.03). In :math:`6 \leq \eta \leq 8` the
  maximum deviation from free-stream speed is 0.0101 (limit 0.025).
  The solver must also reach residual control. Upwind
  convection thickens the layer relative to the table; a moderate
  offset is therefore expected on this mesh.  A much thicker layer or a
  wrong wall slope points to viscosity, wall BC, or station extraction
  errors.

References
----------

* L. Howarth,
  *On the solution of the laminar boundary layer equations*,
  Proceedings of the Royal Society of London. Series A **164**, 547–579
  (1938).
  https://doi.org/10.1098/rspa.1938.0037

Run::

    uv run python -m validations.flow.blasius.run
