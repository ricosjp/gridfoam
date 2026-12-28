Lid-driven cavity (Re = 1000)
=============================

At Re = 1000 the mean gap from the numerical benchmark rises to about
0.014 for both components. Compare :doc:`ghia_cavity` at Re = 100.

Results
-------

.. csv-table::
   :file: /_static/validations/flow/ghia_re1000/centerlines.csv
   :header-rows: 1

MAE is the mean absolute error at the published centerline stations.

.. figure:: /_static/validations/flow/ghia_re1000/centerlines.png
   :alt: Ghia cavity Re 1000 centerline velocities
   :align: center
   :width: 95%

   Centerline :math:`u` and :math:`v` against Ghia's Re = 1000 table.

Compared with Re = 100, the near-wall peaks are stronger and closer
to the walls.  Markers are the published reference points.

**Checks**

Require residual convergence and check each velocity component
independently against the limit in the table. If the peaks look too
smooth, check the convection scheme and the resolution near the walls.

Setup
-----

.. figure:: /_static/validations/flow_ghia_re1000.svg
   :alt: Lid-driven square cavity with clockwise circulation and two centerline sampling cuts.
   :align: center
   :width: 65%

   The arrow indicates the main circulation. The vertical dashed cut samples
   :math:`u` at :math:`x=0.5`; the horizontal cut samples :math:`v` at
   :math:`y=0.5`.

Same geometry as the Re = 100 cavity, with :math:`\nu = 0.001` so
:math:`Re = 1000`.  The mesh is :math:`65\times 65`.  Convection is
central (``Gauss linear``).  Centerline samples are the Re = 1000 columns
of Tables I and II of Ghia et al. The lower-Reynolds-number result
scored against these same data would give an error of about 0.2.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m validations.flow.ghia_re1000.run

References
----------

* U. Ghia, K. N. Ghia and C. T. Shin,
  *High-Re solutions for incompressible flow using the Navier-Stokes
  equations and a multigrid method*,
  Journal of Computational Physics **48**, 387–411 (1982).
  https://doi.org/10.1016/0021-9991(82)90058-4
