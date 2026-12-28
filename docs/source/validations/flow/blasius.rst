Blasius flat plate
==================

The velocity profile approaches the Blasius similarity solution with
a mean absolute gap of 0.015 in the boundary layer.

Results
-------

.. csv-table::
   :file: /_static/validations/flow/blasius/profile.csv
   :header-rows: 1

.. figure:: /_static/validations/flow/blasius/profile.png
   :alt: Blasius profile against Howarth table
   :align: center
   :width: 70%

   :math:`u/U` versus :math:`\eta` at the sample station.

The wall is :math:`\eta = 0` with :math:`u/U = 0`; the free stream is
approached as :math:`\eta` increases.  The reference curve is
Howarth's tabulated :math:`f'`.

**Checks**

The solver must reach residual control. Upwind convection slightly
thickens the layer on this mesh.

Setup
-----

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

Blasius reduced the steady laminar flat-plate boundary layer to an ODE
in the similarity variable :math:`\eta`.  Howarth (1938) tabulated
:math:`f'(\eta)`.  This page compares :math:`u/U` with that table.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m validations.flow.blasius.run

References
----------

* L. Howarth,
  *On the solution of the laminar boundary layer equations*,
  Proceedings of the Royal Society of London. Series A **164**, 547–579
  (1938).
  https://doi.org/10.1098/rspa.1938.0037
