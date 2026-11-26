Navier–Stokes on refined meshes
===============================

Path
  ``verifications/order/navier_stokes_refined/``

Purpose
-------

Measure the order of the full SIMPLE solver, momentum, pressure and the
Rhie–Chow face flux together, on a mesh with 2:1 faces.

Method
------

.. figure:: /_static/verifications/order_navier_stokes_refined.svg
   :alt: Kovasznay streamlines on a coarse grid with a box refined once; the coarse cells next to the 2:1 faces are shaded.
   :align: center
   :width: 70%

   The box is refined once. The error is measured over the whole domain
   and, separately, in the shaded coarse cells that share a 2:1 face
   with the box. Every boundary takes the exact velocity.

Kovasznay's exact solution at :math:`\mathrm{Re} = 40` (the case of
:doc:`../analytical/kovasznay`, every boundary at the exact velocity) is
converged with SIMPLEC on root meshes of :math:`12\times16`,
:math:`24\times32` and :math:`48\times64` cells, with and without a box
:math:`[-0.125, 0.625]\times[0.25, 1.0]` refined once. The box spans the
region where the solution varies most, so its 2:1 faces carry strong
gradients. Three series are compared: the uniform mesh and the refined
mesh with ``Gauss linear orthogonal``, and the refined mesh with ``Gauss
linear corrected`` / ``corrected`` and one non-orthogonal corrector.

Two errors are measured: the volume-weighted RMS velocity error over the
domain, and the largest velocity error in the cells that touch a 2:1
face.

Results
-------

.. figure:: /_static/verifications/order/navier_stokes_refined/convergence.png
   :alt: Velocity error against root cell size, over the whole domain and in the cells next to 2:1 faces
   :align: center
   :width: 100%

   Left: RMS velocity error over the whole domain. Right: largest
   velocity error in the cells next to 2:1 faces (refined meshes only).

.. list-table:: Observed orders on the finest pair
   :header-rows: 1

   * - Series
     - RMS error
     - Next to 2:1 faces
   * - uniform, orthogonal
     - 2.15
     - —
   * - refined, orthogonal
     - 2.15
     - 1.18
   * - refined, corrected
     - 2.14
     - 1.95

How to read the figure
  On the left the three series lie on top of each other: the RMS error
  is dominated by the cells away from the box and is second order on
  every mesh. The difference shows on the right. On the coarse meshes
  both refined series still fall together; on the finest pair
  ``orthogonal`` flattens to order 1.18, as for the Laplacian alone
  (:doc:`spatial_order`), while ``corrected`` keeps following slope 2
  (order 1.95): the coupled solver adds no loss of order of its own at
  the faces.

What good looks like
  The script fails if the RMS order drops below 1.9 for the uniform
  mesh, 0.9 for ``refined, orthogonal`` or 1.8 for ``refined,
  corrected``, or if the order next to the 2:1 faces drops below 0.8 for
  ``orthogonal`` or 1.3 for ``corrected``.

Run::

    uv run python verifications/order/navier_stokes_refined/run.py
