Differentially heated cavity
============================

The computed mean Nusselt number exceeds the reference at all three
Rayleigh numbers. The largest gap, 4.93%, is close to the 5% limit on
this mesh.

Results
-------

.. csv-table::
   :file: /_static/validations/heat/heated_cavity/centerlines.csv
   :header-rows: 1

.. figure:: /_static/validations/heat/heated_cavity/centerlines.png
   :width: 100%
   :align: center
   :alt: Cavity velocity profiles and reference peak positions at three Rayleigh numbers

   Each row shows horizontal velocity on the vertical cut and vertical velocity on the horizontal cut. Dots mark the published peaks.

Nu is the area-averaged negative temperature gradient at the hot wall.
Reversing gravity mirrors the circulation and moves the peaks, even
when their magnitudes and Nu are unchanged.

**Checks**

Require convergence, Nu within 5%, peak speeds within 10% and peak
positions within 0.05 of the reference coordinates.

Setup
-----

.. figure:: /_static/validations/heat_heated_cavity.svg
   :alt: Hot left and cold right cavity walls, insulated horizontal walls, downward gravity and clockwise circulation.
   :align: center
   :width: 65%

   The arrows indicate the main circulation driven by heating on the left and
   cooling on the right. All walls are no slip.

Use the numerical benchmark of de Vahl Davis (1983), Table 1. The
unit square has a hot left wall at 1, a cold right wall at 0 and
insulated horizontal walls. Set :math:`Pr=\nu=0.71` and
:math:`\alpha=1`. Vary only downward gravity to set
:math:`Ra=|g|\beta\Delta T L^3/(\nu\alpha)`. Steady SIMPLE uses
upwind convection on a :math:`32\times32` mesh.

.. csv-table::
   :header: "Ra", "Reference u peak", "y", "Reference v peak", "x"

   1000, 3.649, 0.813, 3.697, 0.178
   10000, 16.178, 0.823, 19.617, 0.119
   100000, 34.730, 0.855, 68.590, 0.066

Limitations
-----------

The sweep uses a single mesh. A separate refinement study would be
needed to estimate the discretization error. See the
:doc:`temperature field <../../examples/flow>` at Ra = 1000.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m validations.heat.heated_cavity.run

References
----------

* G. de Vahl Davis,
  *Natural convection of air in a square cavity: A bench mark numerical
  solution*,
  International Journal for Numerical Methods in Fluids **3**, 249–264
  (1983).
  https://doi.org/10.1002/fld.1650030305

* G. de Vahl Davis and I. P. Jones,
  *Natural convection in a square cavity: A comparison exercise*,
  International Journal for Numerical Methods in Fluids **3**, 227–248
  (1983).
  https://doi.org/10.1002/fld.1650030304
