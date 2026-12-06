Immersed boundary
=================

Path
  ``verifications/order/immersed_boundary/``

Purpose
-------

Measure how the error of the axis-projected immersed boundary falls with
the cell size, for a plane wall at any position relative to the grid and
for a curved wall, and check the wall shear stress and heat rate that the
post-processing integrates over immersed patches.

The axis-projected grid does not classify cells as fluid or solid. Every
region that an immersed surface cuts off is solved with the wall
condition on its side, and the force integration adds the tractions of
both sides of a surface. Both problems here have an exact solution in
every region, so every region is scored and both sides of the wall are
checked.

Method
------

.. figure:: /_static/verifications/order_immersed_boundary.svg
   :alt: A column cut by two immersed slabs at an offset, and an annulus between two immersed circles on a Cartesian grid.
   :align: center
   :width: 100%

   Left: a column cut by two immersed walls that sit a fraction
   :math:`\theta` of a cell past a cell face. Right: two immersed circles
   on a uniform grid.

Both problems use ``Gauss linear orthogonal`` on uniform one-cell-thick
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

Results
-------

.. figure:: /_static/verifications/order/immersed_boundary/convergence.png
   :alt: Errors against cell size for plane and curved immersed walls, and wall shear errors on both sides of the wall against its offset
   :align: center
   :width: 100%

   Left: velocity error over all regions (solid) and channel-side wall
   shear error (dashed), one colour per wall offset :math:`\theta`. Centre: wall shear errors on each side and their
   total through one cell of wall offset. Right: temperature error over
   all regions and heat-rate error for the curved walls.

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

How to read the figure
  The velocity is second order in every region wherever the walls sit.
  The wall shear stress on each side uses the two-point difference
  between the nearest cell and the wall, which is first order on a
  curved profile, as on body-fitted meshes; its error stays within about
  half a cell width times :math:`|u''|` through the whole offset sweep.
  The two sides err in opposite directions, so the patch total, which is
  what a force coefficient reports, is far more accurate than either
  side, except when a cell centre lies on the wall and both sides use a
  one-sided gradient. On the curved walls the error concentrates in cut
  cells at an angle to the grid, so the field converges between first and
  second order while the integrated heat rate keeps second order.

What good looks like
  The script fails if the velocity order drops below 1.9 for any offset,
  the wall shear order below 0.9, the wall shear error on either side on
  80 cells above 2 %, or any offset of the sweep above 6 % on 20 cells;
  if the patch total differs from the sum of its sides; or if the
  curved-wall field order drops below 1.3, the heat-rate order below 1.7,
  or the heat-rate error on 512 cells above :math:`10^{-4}`.

Notes
-----

Found by this case
  A cell whose centre lies within about a tenth of a cell of the wall is
  held at the wall value. The force integration used to difference that
  cell against the wall and reported zero shear stress on that side, and
  its Gauss gradient, which places the wall value on the cut cell face,
  reported half. It now uses the one-sided gradient from the cell's
  coupled neighbours, which the offset sweep checks.

Run::

    uv run python -m verifications.order.immersed_boundary.run
