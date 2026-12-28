Lid-driven cavity (Re = 100)
============================

Both centerline velocities agree with the numerical benchmark of Ghia,
Ghia and Shin (1982) to within 0.003 in mean absolute error.

Results
-------

.. csv-table::
   :file: /_static/validations/flow/ghia_cavity/centerlines.csv
   :header-rows: 1

MAE is the mean absolute error at the published centerline stations.

.. figure:: /_static/validations/flow/ghia_cavity/centerlines.png
   :alt: Ghia cavity Re 100 centerline velocities
   :align: center
   :width: 95%

   Left: :math:`u(y)` on the vertical centerline.  Right: :math:`v(x)`
   on the horizontal centerline.  Markers are Ghia's tabulated points.

The left panel shows secondary motion near the bottom wall (negative
:math:`u`) and the lid-driven peak at the top.  The right panel shows
the side-wall jets of vertical velocity.

**Checks**

Require residual convergence and check each velocity component
independently against the limit in the table. If the peaks look too
smooth, check the convection scheme and the resolution near the walls.

Setup
-----

.. figure:: /_static/validations/flow_ghia_cavity.svg
   :alt: Lid-driven square cavity with clockwise circulation and two centerline sampling cuts.
   :align: center
   :width: 65%

   The arrow indicates the main circulation. The vertical dashed cut samples
   :math:`u` at :math:`x=0.5`; the horizontal cut samples :math:`v` at
   :math:`y=0.5`.

A unit square has a moving lid of speed 1 and no-slip on the other
walls.  With :math:`\nu = 0.01` the Reynolds number is
:math:`Re = 100`.  Steady SIMPLE on a :math:`41\times 41` mesh compares
the vertical and horizontal centerline samples with Tables I and II.
Ghia et al. used a :math:`129\times129` mesh at this Reynolds number.
Table I samples :math:`u` on the vertical cut and Table II samples
:math:`v` on the horizontal cut.

Limitations
-----------

The :doc:`cavity example <../../examples/getting_started>` is a transient
Re = 10 case. Use the steady setup here to compare with Ghia.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m validations.flow.ghia_cavity.run

References
----------

* U. Ghia, K. N. Ghia and C. T. Shin,
  *High-Re solutions for incompressible flow using the Navier-Stokes
  equations and a multigrid method*,
  Journal of Computational Physics **48**, 387–411 (1982).
  https://doi.org/10.1016/0021-9991(82)90058-4
