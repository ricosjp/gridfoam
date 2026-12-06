Convection across refinement levels
===================================

Path
  ``verifications/schemes/advection_refined/``

Purpose
-------

Check that convection stays conservative, bounded where the scheme
promises it, and as accurate as on a uniform mesh when a profile crosses
2:1 faces.

Method
------

.. figure:: /_static/verifications/schemes_advection_refined.svg
   :alt: A strip with a refined box; a smooth pulse starts upstream of the box and is carried past it.
   :align: center
   :width: 100%

   The pulse (or square wave) enters the refined box across 2:1 faces,
   runs along 2:1 faces inside it, and leaves it again.

:math:`\partial q/\partial t + \partial q/\partial x = 0` on the strip
:math:`[0, 1.5]\times[0, 0.25]` with :math:`q = 0` at the inlet. The box
:math:`[0.375, 0.625]\times[0.0625, 0.1875]` is refined once, so a
profile crosses 2:1 faces normal to the flow on entering and leaving the
box and runs along 2:1 faces parallel to it. A smooth :math:`\cos^4`
pulse and a square wave start at :math:`x = 0.15` and move by 0.6, past
the box, with ``backward`` time integration at Courant number 0.25 on
the fine cells and three outer passes per step. The smooth pulse is run
on 32, 64 and 128 root cells along :math:`x` (per unit length), on the
refined and on uniform meshes; the square wave on 64.

Results
-------

.. figure:: /_static/verifications/schemes/advection_refined/advection.png
   :alt: Smooth-pulse error against cell size on refined and uniform meshes, and the square wave after crossing the refined box
   :align: center
   :width: 100%

   Left: smooth-pulse error, refined (solid) and uniform (dotted).
   Right: square wave after the crossing, averaged over :math:`y`; the box
   is shaded.

.. list-table:: Smooth-pulse order (finest pair) and square-wave behaviour
   :header-rows: 1

   * - Scheme
     - Uniform
     - Refined
     - Outside :math:`[0, 1]`
     - Change of total
   * - upwind
     - 0.35
     - 0.37
     - 0
     - :math:`1.5\times10^{-10}`
   * - limitedLinear
     - 1.35
     - 1.42
     - :math:`2\times10^{-16}`
     - :math:`2\times10^{-12}`
   * - vanLeer
     - 1.64
     - 1.67
     - :math:`2.2\times10^{-3}`
     - :math:`6\times10^{-13}`
   * - linearUpwind
     - 1.56
     - 1.53
     - 0.096
     - :math:`9\times10^{-12}`
   * - linear
     - 1.55
     - 1.72
     - 0.45
     - :math:`2\times10^{-12}`

How to read the figure
  The refined mesh is never less accurate than the uniform one and
  converges at the same rate, and every scheme keeps the total amount to
  round-off. ``upwind`` and ``limitedLinear`` stay inside the initial
  bounds. ``vanLeer`` overshoots by 0.2 %: its gradient ratio is
  extrapolated with the cell gradient along the centre-to-centre line,
  which is not normal to a 2:1 face, so the TVD bound of a uniform mesh
  (see :doc:`advection`) is not guaranteed there. On these meshes the
  schemes are not yet asymptotic (the upwind diffusion spans the pulse),
  hence the low orders, which are reported rather than judged against
  their formal values.

  The exact solution is uniform in :math:`y`, but the rows through the
  box are resolved more finely, so the discrete solution varies across
  :math:`y` by a few per cent at these resolutions; the script reports
  that spread.

What good looks like
  The script fails if the refined order falls more than 0.3 below the
  uniform order or the refined error exceeds the uniform one; if the total
  changes by more than :math:`10^{-8}`; if ``upwind`` or
  ``limitedLinear`` leave :math:`[0, 1]` by more than :math:`10^{-10}`, or
  ``vanLeer`` by more than :math:`5\times10^{-3}`.

Run::

    uv run python -m verifications.schemes.advection_refined.run
