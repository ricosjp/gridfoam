Lid-driven cavity (Re = 1000)
=============================

Path
  ``validations/flow/ghia_re1000/``

Purpose
-------

Stress the same cavity coupling at a higher Reynolds number, where
convection dominates and the secondary vortices strengthen, against
Ghia, Ghia and Shin (1982).

Benchmark origin
----------------

See :doc:`ghia_cavity`.  This page uses the :math:`Re = 1000` columns of
Tables I and II.  The near-wall peaks lie closer to the walls than at
:math:`Re = 100`.

Method
------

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
of Ghia *et al.*  The run must reach its residual control (about 1050
iterations), and the mean absolute gap must stay below :math:`0.025` for
both components; a converged Re = 100 flow scored against this table
gives about :math:`0.2`.

Results
-------

.. figure:: /_static/validations/flow/ghia_re1000/centerlines.png
   :alt: Ghia cavity Re 1000 centerline velocities
   :align: center
   :width: 95%

   Centerline :math:`u` and :math:`v` against Ghia's Re = 1000 table.

How to read the figure
  Compared with Re = 100, the near-wall peaks are stronger and closer
  to the walls.  Markers are the published reference points.

What good looks like
  Peak locations and the overall S-shape should match Ghia; the mean
  gaps are about :math:`0.014` for both components.  Excessive
  smearing of near-wall peaks usually means too much numerical
  diffusion (wrong convection scheme or too coarse a mesh).

References
----------

* U. Ghia, K. N. Ghia and C. T. Shin,
  *High-Re solutions for incompressible flow using the Navier-Stokes
  equations and a multigrid method*,
  Journal of Computational Physics **48**, 387–411 (1982).
  https://doi.org/10.1016/0021-9991(82)90058-4

Run::

    uv run python -m validations.flow.ghia_re1000.run
