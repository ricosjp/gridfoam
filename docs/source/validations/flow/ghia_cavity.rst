Lid-driven cavity (Re = 100)
============================

Path
  ``validations/flow/ghia_cavity/``

Purpose
-------

Benchmark the steady laminar incompressible solver on the classic
lid-driven cavity against the centreline tables of Ghia, Ghia and Shin
(1982).

Benchmark origin
----------------

Ghia, Ghia and Shin (1982) published fine-mesh centreline velocities for
the lid-driven square cavity, including the secondary corner eddies on
which earlier fields disagreed.  This page uses the :math:`Re = 100`
columns of their Table I (:math:`u` on the vertical centreline) and
Table II (:math:`v` on the horizontal centreline).

Method
------

.. figure:: /_static/validations/flow_ghia_cavity.svg
   :alt: Lid-driven square cavity with clockwise circulation and two centreline sampling cuts.
   :align: center
   :width: 65%

   The arrow indicates the main circulation. The vertical dashed cut samples
   :math:`u` at :math:`x=0.5`; the horizontal cut samples :math:`v` at
   :math:`y=0.5`.

A unit square has a moving lid of speed 1 and no-slip on the other
walls.  With :math:`\nu = 0.01` the Reynolds number is
:math:`Re = 100`.  Steady SIMPLE on a :math:`41\times 41` mesh compares
the vertical and horizontal centreline samples with Tables I and II.
Ghia's mesh for this Reynolds number is :math:`129\times 129`.  The run
must reach its residual control (about 270 iterations), and the mean
absolute gap to the tabulated points must stay below :math:`0.008` for
both components.  That is about three times the converged gap; a run at
:math:`Re = 50`, or Stokes flow, exceeds it.

Results
-------

.. figure:: /_static/validations/flow/ghia_cavity/centrelines.png
   :alt: Ghia cavity Re 100 centreline velocities
   :align: center
   :width: 95%

   Left: :math:`u(y)` on the vertical centreline.  Right: :math:`v(x)`
   on the horizontal centreline.  Markers are Ghia's tabulated points.

How to read the figure
  The left panel shows secondary motion near the bottom wall (negative
  :math:`u`) and the lid-driven peak at the top.  The right panel shows
  the side-wall jets of vertical velocity.

What good looks like
  On :math:`41\times 41` the curves follow Ghia's points closely: the
  mean gaps are about :math:`0.001` for :math:`u` and :math:`0.003` for
  :math:`v`.  A missing secondary
  recirculation or wrong peak location indicates a convection or
  boundary-condition error.

References
----------

* U. Ghia, K. N. Ghia and C. T. Shin,
  *High-Re solutions for incompressible flow using the Navier-Stokes
  equations and a multigrid method*,
  Journal of Computational Physics **48**, 387–411 (1982).
  https://doi.org/10.1016/0021-9991(82)90058-4

Run::

    uv run python -m validations.flow.ghia_cavity.run
