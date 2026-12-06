Circular cylinder
=================

Path
  ``validations/flow/cylinder/``

Purpose
-------

Compare the drag and the closed-wake length of steady flow past a
circular cylinder with the literature, on immersed-boundary meshes with
surface refinement, and check that the inside of the cylinder, which the
axis-projected grid also solves, adds nothing to the drag.

Method
------

.. figure:: /_static/validations/flow_cylinder.svg
   :alt: A cylinder in a 45 by 30 slab with uniform inlet, slip sides and pressure outlet, and the closed wake behind it.
   :align: center
   :width: 100%

   Left: the domain, not to scale in the refinement boxes. Right: the
   closed wake of length :math:`L` measured from the rear of the
   cylinder.

A cylinder of diameter :math:`D = 1` sits in a uniform stream
:math:`U = 1` on the slab :math:`[-15, 30] \times [-15, 15]`, one root
cell thick with ``empty`` front and back; the sides are ``slip`` and the
outlet holds :math:`p = 0`. The cylinder is an open STL extruded past the
slab, so Fluxel refines its cut cells to the surface level :math:`L`
through the whole thickness and gridfoam merges each stack back into one
cell. Boxes in the wake are refined to :math:`L-1` and :math:`L-2`, so
cut cells meet coarser cells across 2:1 faces. SIMPLEC with
``linearUpwind`` and ``Gauss linear corrected`` is converged for
:math:`\nu = 1/\mathrm{Re}` at :math:`\mathrm{Re} = 20` and 40 on
:math:`L = 3, 4, 5`, a wall spacing of :math:`D/8`, :math:`D/16` and
:math:`D/32`.

:math:`C_d` comes from the force integration over the cylinder patch.
:math:`L/D` runs from the rear of the cylinder to where the centreline
velocity turns positive. The drag from the faces whose cell lies inside
the cylinder is reported on its own.

Reference values for an unbounded stream (sources under References):

.. list-table::
   :header-rows: 1

   * - Source
     - :math:`C_d`, Re = 20 / 40
     - :math:`L/D`, Re = 20 / 40
   * - Dennis & Chang (1970), computation
     - 2.045 / 1.522
     - 0.94 / 2.35
   * - Fornberg (1980), computation
     - 2.00 / 1.50
     - —
   * - Coutanceau & Bouard (1977), experiment
     - —
     - 0.93 / 2.13

The side walls block 3.3 % of the slab, which raises the drag by a few
per cent over an unbounded stream.

Results
-------

.. figure:: /_static/validations/flow/cylinder/convergence.png
   :alt: Drag coefficient and wake length against wall spacing for Re 20 and 40, with Dennis and Chang reference lines
   :align: center
   :width: 100%

   :math:`C_d` and :math:`L/D` against the wall spacing. Dashed lines:
   Dennis & Chang.

.. list-table:: Re = 20
   :header-rows: 1

   * - Wall spacing
     - Cells
     - :math:`C_d` (pressure + viscous)
     - :math:`L/D`
     - Inside
   * - :math:`D/8`
     - 2 169
     - 1.848 (1.176 + 0.672)
     - 0.682
     - :math:`10^{-11}`
   * - :math:`D/16`
     - 5 061
     - 1.905 (1.169 + 0.736)
     - 0.812
     - :math:`10^{-11}`
   * - :math:`D/32`
     - 16 209
     - 2.001 (1.217 + 0.785)
     - 0.904
     - :math:`10^{-17}`
   * - :math:`D/64` (one-off run)
     - 59 997
     - 2.016
     - 0.924
     - :math:`10^{-17}`

.. list-table:: Re = 40
   :header-rows: 1

   * - Wall spacing
     - :math:`C_d` (pressure + viscous)
     - :math:`L/D`
   * - :math:`D/8`
     - 1.387 (1.016 + 0.371)
     - 2.420
   * - :math:`D/16`
     - 1.398 (0.955 + 0.443)
     - 2.117
   * - :math:`D/32`
     - 1.485 (0.985 + 0.500)
     - 2.209

How to read the figure
  The drag and the wake length approach the references as the wall
  spacing falls; from :math:`D/32` to :math:`D/64` the drag at
  :math:`\mathrm{Re} = 20` moves by 0.8 % and the wake length by 2 %. How
  the circle cuts the cells changes from level to level, so the coarse
  meshes do not converge at a steady rate; :math:`D/8` in particular is
  outside the asymptotic range, and the results are not extrapolated.
  The viscous drag converges more slowly than the pressure drag, as the
  wall shear stress is first order (see
  :doc:`../../verifications/order/immersed_boundary`).

What good looks like
  On :math:`D/32` the script requires :math:`C_d \in [1.95, 2.15]` and
  :math:`L/D \in [0.85, 1.00]` at :math:`\mathrm{Re} = 20`, and
  :math:`C_d \in [1.45, 1.62]` and :math:`L/D \in [2.05, 2.40]` at
  :math:`\mathrm{Re} = 40`; and the inside of the cylinder must carry less
  than 1 % of the drag.

Notes
-----

Found by this case
  Fluxel marked a face immersed only when the axis rays from both of its
  cell centres hit the surface. Across a 2:1 face the two centres lie on
  different lines, so where a cut cell met a coarser cell the surface
  could cross one ray and miss the other; the face stayed an ordinary
  face and joined the inside of the cylinder to the stream. Flow then ran
  through the cylinder and the inside carried 4–8 % of the drag. Fluxel
  now cuts such a face when either ray hits and completes the other side
  from the plane of the hit triangle; the inside share is now at
  round-off. With ``fluxel-cfd`` 0.3.1 from PyPI, which predates that
  change, the inside-drag check of this case fails.

References
----------

* S. C. R. Dennis and G.-Z. Chang,
  *Numerical solutions for steady flow past a circular cylinder at
  Reynolds numbers up to 100*,
  Journal of Fluid Mechanics **42**, 471–489 (1970).
  https://doi.org/10.1017/S0022112070001428

* B. Fornberg,
  *A numerical study of steady viscous flow past a circular cylinder*,
  Journal of Fluid Mechanics **98**, 819–855 (1980).
  https://doi.org/10.1017/S0022112080000419

* M. Coutanceau and R. Bouard,
  *Experimental determination of the main features of the viscous flow
  in the wake of a circular cylinder in uniform translation. Part 1.
  Steady flow*, Journal of Fluid Mechanics **79**, 231–256 (1977).
  https://doi.org/10.1017/S0022112077000135

Run::

    uv run python -m validations.flow.cylinder.run
