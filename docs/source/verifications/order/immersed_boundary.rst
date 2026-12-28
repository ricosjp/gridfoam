Immersed boundary
=================

On uniform meshes, velocity near a plane wall converges at second order
and shear stress on each side at first order. Local refinement changes
the measured heat-rate order for the curved wall.

Results
-------

**Uniform grids**

.. figure:: /_static/verifications/order/immersed_boundary/convergence.png
   :alt: Errors against cell size for plane and curved immersed walls, and wall shear errors on both sides of the wall against its offset
   :align: center
   :width: 100%

   The top row compares plane-wall velocity and shear errors across
   offsets. The lower panels compare prescribed temperature and flux
   on curved walls.

.. list-table:: Observed orders
   :header-rows: 1

   * - Quantity
     - Order
     - Finest mesh
   * - Plane walls, velocity in all regions (every :math:`\theta`)
     - 2.00
     - :math:`4\times10^{-5}` on 80 cells
   * - Plane walls, wall shear stress on each side
     - 1.00
     - :math:`\le 0.6\,\%` on 80 cells
   * - Curved walls, maximum temperature error
     - 1.58
     - :math:`3.4\times10^{-5}` on 512 cells
   * - Curved walls, L2 temperature error
     - 1.65
     - :math:`1.1\times10^{-5}`
   * - Curved walls, heat rate
     - 1.99
     - :math:`6\times10^{-6}` relative
   * - Curved Neumann wall, maximum temperature error
     - 1.33
     - :math:`1.3\times10^{-4}` on 512 cells
   * - Curved Neumann wall, L2 temperature error
     - 1.66
     - :math:`2.1\times10^{-5}`
   * - Curved Neumann wall, heat rate
     - 1.88
     - :math:`1.3\times10^{-5}` relative

The velocity is second order in every region wherever the walls sit.
The wall shear stress on each side uses the two-point difference
between the nearest cell and the wall, which is first order on a
curved profile, as on body-fitted meshes; its error stays within about
half a cell width times :math:`|u''|` through the whole offset sweep.
The two sides err in opposite directions, so the patch total, which is
what a force coefficient reports, is far more accurate than either
side, except when a cell center lies on the wall and both sides use a
one-sided gradient. On the curved walls the error concentrates in cut
cells at an angle to the grid, so the field converges between first and
second order while the integrated heat rate keeps second order. The
Neumann circle behaves the same; its maximum error converges more
slowly than with a fixed value because nothing pins the cut cells.

**Checks**

The script fails if the velocity order drops below 1.9 for any offset,
the wall shear order below 0.9, the wall shear error on either side on
80 cells above 2 %, or any offset of the sweep above 6 % on 20 cells;
if the patch total differs from the sum of its sides; or if, for either
curved study, the field order drops below 1.3, the heat-rate order below
1.7, or the heat-rate error on 512 cells above :math:`10^{-4}`.

**Local refinement across a curved boundary**

.. csv-table::
   :file: /_static/verifications/order/immersed_boundary/refinement.csv
   :header-rows: 1

.. figure:: /_static/verifications/order/immersed_boundary/refinement.png
   :width: 100%
   :align: center
   :alt: Temperature and heat-rate errors for uniform and locally refined meshes

   The orthogonal stencil gives a heat-rate order of 1.13 on the refined sequence.

These runs use 16, 32, 64 and 128 background cells per side. Refine
the central box :math:`[-0.5,0.5]^2` by one level in the square
:math:`[-1,1]^2` and refine the surface cells. The 2:1 interfaces
change the error trend. Both measured orders must reach 0.9 and
both errors on the finest mesh must stay below 0.001.

Setup
-----

.. figure:: /_static/verifications/order_immersed_boundary.svg
   :alt: A column cut by two immersed slabs at an offset, and an annulus between two immersed circles on a Cartesian grid.
   :align: center
   :width: 100%

   Left: a column cut by two immersed walls that sit a fraction
   :math:`\theta` of a cell past a cell face. Right: two immersed circles
   on a uniform grid.

All problems use ``Gauss linear orthogonal`` on uniform one-cell-thick
meshes. Cells that a surface passes (numerically) through are held at the
wall value, as the case solvers do.

Plane walls at any offset
   The same equation holds in every cell of the column,

   .. math::

      \nu \frac{\mathrm{d}^2 u}{\mathrm{d}y^2} = -G,
      \qquad u = 0 \text{ at } y = 0,\ a,\ b,\ H,

   where :math:`y = a, b` are immersed walls and :math:`y = 0, H` the
   domain ends. Each of the three regions holds its own parabola
   :math:`u = \frac{G}{2\nu}(y - y_0)(y_1 - y)`. With :math:`G = 2\nu` and
   :math:`b - a = 1` the lower wall carries the shear stress
   :math:`\nu(b - a) = 1` on its channel side and :math:`\nu a` on the side
   facing :math:`y = 0`. The walls sit :math:`\theta` cells past a cell
   face for :math:`\theta \in \{0.001, 0.05, 0.25, 0.5, 0.75, 0.999\}`
   on 10 to 80 cells across the channel, and :math:`\theta` is swept
   through one cell on 20 cells. Each side of the lower wall is
   integrated on its own with ``integrate_forces``; ``ForceEvaluator`` on
   the whole patch must return their sum.

Curved walls
   :math:`\nabla^2 T = 0` with :math:`T = 1` on an immersed circle of
   radius :math:`R_1 = 0.3`, and :math:`T = 0` on a circle of radius
   :math:`R_2 = 0.8` and on the box :math:`[-1, 1]^2`. The annulus holds
   :math:`T = \ln(r/R_2)/\ln(R_1/R_2)`, the disc :math:`T = 1` and the
   corners :math:`T = 0`; the error is taken over all of them, on 16 to
   512 cells across. The heat rate :math:`\sum \partial T/\partial n\,
   |S_f|` over the annulus side of the inner circle is compared with
   :math:`2\pi d/\ln(R_2/R_1)` for the depth :math:`d`. The circles are
   extruded past the front and back patches. How a circle cuts the cells
   changes irregularly from mesh to mesh, so the order is the
   least-squares slope over all meshes.

Curved Neumann wall
   The same annulus with the outer circle held at the exact outward
   gradient :math:`\partial T/\partial n = 1/(R_2\ln(R_1/R_2))` instead
   of :math:`T = 0`. The gradient is normal to the wall, whereas a cut
   face keeps the axis of its background face; the face takes the axial
   component :math:`|\mathbf{n}\cdot\mathbf{e}_\text{axis}|\,
   \partial T/\partial n`, so the flux summed over the cut faces is the
   wall area times the gradient. The disc and the annulus keep their exact
   fields, and the heat rate through the inner circle its exact value. The
   corners, bounded by the box and the Neumann circle, have no closed form
   and are not scored.

Limitations
-----------

Found by this case
  A cell whose center lies within about a tenth of a cell of the wall is
  held at the wall value. The force integration used to difference that
  cell against the wall and reported zero shear stress on that side, and
  its Gauss gradient, which places the wall value on the cut cell face,
  reported half. It now uses the one-sided gradient from the cell's
  coupled neighbours, which the offset sweep checks.

  A fixed gradient on a cut face used to be applied along the face axis
  as given. On a wall at an angle to the grid the axial gradient is only
  :math:`|\mathbf{n}\cdot\mathbf{e}_\text{axis}|` of the wall-normal
  one, so the wall flux was overcounted by
  :math:`|n_x| + |n_y| + |n_z|`, about 1.3 on a circle, and the
  temperature error stalled near 0.11 under refinement. ``fixedGradient``
  and the ``flux`` and ``power`` modes of
  ``externalWallHeatFluxTemperature`` now project the gradient on the
  face axis. The Robin conditions (the ``coefficient`` mode and
  ``MarshakRadiation``) likewise use the wall-normal distance
  :math:`|\mathbf{d}\cdot\mathbf{n}|` instead of the axial one.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m verifications.order.immersed_boundary.run
