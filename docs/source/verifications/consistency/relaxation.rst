Relaxation independence
=======================

Path
  ``verifications/consistency/relaxation/``

Purpose
-------

Check that the converged SIMPLE solution does not depend on how it was
reached: the pressure relaxation factor and the SIMPLE/SIMPLEC choice
must not move it, and the momentum relaxation factor, which enters the
Rhie–Chow face flux, may move it only far below the discretisation
error.

Method
------

.. figure:: /_static/verifications/consistency_relaxation.svg
   :alt: Streamlines of Kovasznay flow at Re = 40 on a rectangle whose boundaries take the exact velocity.
   :align: center
   :width: 50%

   Kovasznay flow at :math:`\mathrm{Re} = 40` on
   :math:`[-0.5, 1] \times [-0.5, 1.5]`; every boundary takes the exact
   velocity.

The case of :doc:`../analytical/kovasznay`, which has an exact solution and no
singular points, is converged to residuals of :math:`10^{-11}` on
:math:`12\times16`, :math:`24\times32` and :math:`48\times64` cells with:

.. list-table::
   :header-rows: 1

   * - Variant
     - Momentum factor
     - Pressure factor
   * - SIMPLE (reference)
     - 0.7
     - 0.3
   * - SIMPLE
     - 0.7
     - 0.6
   * - SIMPLEC
     - 0.7
     - 1.0
   * - SIMPLE
     - 0.9
     - 0.1

At convergence the relaxed momentum matrix gives
:math:`\mathbf{H}/A \to \alpha\,\mathbf{H}_0/A_0 + (1-\alpha)\mathbf{u}`
and :math:`r_{AU} = \alpha/A_0`, so the Rhie–Chow pressure smoothing in
the face flux scales with the momentum factor :math:`\alpha`. This is the
OpenFOAM formulation that gridfoam follows. The smoothing term is of
higher order in the mesh spacing on a smooth flow, so its effect must be
small against the discretisation error and fall at least as fast.

Results
-------

.. figure:: /_static/verifications/consistency/relaxation/relaxation.png
   :alt: Discretisation error and the differences caused by the relaxation factors against cell size
   :align: center
   :width: 100%

   Every curve is a velocity difference against the cell size. Blue: the
   discretisation error, for scale. Orange: how far the momentum factor
   moves the converged solution from the reference run. Dashed: how far
   the pressure factor and SIMPLEC move it, at round-off level.

.. list-table:: Velocity differences
   :header-rows: 1

   * - Mesh
     - Discretisation error
     - Momentum factor 0.7 → 0.9
     - Pressure factor, SIMPLEC
   * - 12 × 16
     - :math:`6.3\times10^{-2}`
     - :math:`4.8\times10^{-3}` (7.7 %)
     - :math:`\le 6\times10^{-12}`
   * - 24 × 32
     - :math:`1.3\times10^{-2}`
     - :math:`9.3\times10^{-4}` (7.1 %)
     - :math:`\le 8\times10^{-12}`
   * - 48 × 64
     - :math:`3.0\times10^{-3}`
     - :math:`1.7\times10^{-4}` (5.7 %)
     - :math:`\le 3\times10^{-12}`
   * - Order
     - 2.20
     - 2.41
     -

How to read the figure
  The pressure factor and SIMPLEC agree with the reference to the
  convergence level. The momentum factor moves the solution by 6–8 % of
  the discretisation error, and that share shrinks with the mesh.

What good looks like
  The script fails if the pressure factor or SIMPLEC moves the velocity
  by more than :math:`10^{-9}`, if the momentum factor moves it by more
  than 15 % of the discretisation error on any mesh, or if that shift
  falls more slowly than the discretisation error.

Notes
-----

Flows with singular points
  Where the pressure is singular, as at the lid corners of a driven
  cavity, the smoothing term does not vanish with the mesh. On the Ghia
  cavity at :math:`\mathrm{Re} = 100` the momentum factors 0.5 and 0.9
  give velocities that differ by about 0.02 in the cells next to the lid
  corners on 16 to 64 cells across, while the difference away from the
  corners falls from :math:`3.5\times10^{-3}` to
  :math:`1.5\times10^{-5}`. Compare results near such points with the
  momentum factor fixed.

Run::

    uv run python verifications/consistency/relaxation/run.py
