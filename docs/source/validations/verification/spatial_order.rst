Spatial order of accuracy
=========================

Path
  ``validations/verification/spatial_order/``

Purpose
-------

Measure the observed order of the Laplacian on uniform meshes and on
octrees with 2:1 hanging faces, and show which ``snGrad`` variant keeps
second order where refinement levels meet.

Method
------

.. figure:: /_static/validations/verification_spatial_order.svg
   :alt: A slice of the unit cube with a refined central box, and a hanging face whose owner-neighbour vector is not parallel to the face normal.
   :align: center
   :width: 100%

   Left: slice :math:`z = 0.5` of the unit cube with the refined box
   :math:`[0.25, 0.75]^3`. Right: a 2:1 hanging face; the owner-neighbour
   vector :math:`\mathbf{d}` has a tangential part :math:`\mathbf{t}`
   relative to the face normal :math:`\mathbf{n}`.

The manufactured problem on the unit cube is

.. math::

   -\nabla^2 \psi = 3\pi^2 \sin(\pi x)\sin(\pi y)\sin(\pi z),
   \qquad
   \psi = 0 \text{ on } \partial\Omega,

with exact solution :math:`\psi = \sin(\pi x)\sin(\pi y)\sin(\pi z)`.
Four series are solved on root meshes of 8, 16, 32 and 48 cells per side:

``uniform, orthogonal``
   No refinement.
``refined, orthogonal`` / ``uncorrected`` / ``corrected``
   The central box is split once, so the hanging faces lie on a fixed
   surface while every cell shrinks. ``corrected`` repeats the solve until
   the explicit hanging-face correction changes the solution by less than
   :math:`10^{-10}`, which is what ``nNonOrthogonalCorrectors`` does in a
   solver loop.

The observed order between root sizes :math:`h_1` and :math:`h_2` is
:math:`p = \ln(e_1/e_2) / \ln(h_1/h_2)`, evaluated on the two finest meshes.

``2-D refined, orthogonal`` / ``corrected``
   The same problem without the :math:`z` factor
   (:math:`-\nabla^2\psi = 2\pi^2\sin(\pi x)\sin(\pi y)`) on a
   one-cell-thick mesh with ``empty`` front and back, and the square
   :math:`[0.25, 0.75]^2` split once.

One-cell-thick 2-D meshes
   Fluxel refines isotropically, so a refined region also splits the
   thickness of a 2-D mesh into a stack of cells. Left as it is, that
   stack has internal faces next to ``empty`` faces, which breaks the
   closed-surface identity :math:`\sum_f \mathbf{S}_f = 0`, and its cell
   centres are offset from the mid-plane by a fixed fraction of the
   thickness while the in-plane cells shrink; the error then stops
   decreasing with refinement. ``AxisProjectedGrid.with_empty_patches``
   and the case runner therefore merge every stack back into one cell
   spanning the thickness, which gives the quadtree mesh OpenFOAM would
   use. The 2-D series check that merged mesh. A mesh whose refinement or
   immersed surface does not span the whole thickness is rejected.

Results
-------

.. figure:: /_static/validations/verification/spatial_order/convergence.png
   :alt: Volume-weighted L2 and maximum error against root cell size for the four series
   :align: center
   :width: 100%

   Error against root cell size. Grey lines are slope 1 and slope 2.

.. list-table:: Observed order on the two finest meshes
   :header-rows: 1

   * - Series
     - L2
     - Maximum
   * - uniform, orthogonal
     - 2.00
     - 2.00
   * - refined, orthogonal
     - 1.01
     - 0.88
   * - refined, uncorrected
     - 0.98
     - 0.81
   * - refined, corrected
     - 2.01
     - 2.07
   * - 2-D refined, orthogonal
     - 0.98
     - 0.80
   * - 2-D refined, corrected
     - 2.01
     - 2.06

How to read the figure
  On uniform meshes every ``snGrad`` variant is the same two-point
  difference and the error falls as :math:`h^2`. On refined meshes
  ``orthogonal`` and ``uncorrected`` ignore the tangential part of
  :math:`\mathbf{d}`, which leaves an :math:`O(1)` flux error on the
  hanging faces. The global error then falls only as :math:`h`, and the
  maximum error, located next to the refined box, falls more slowly still.

What good looks like
  ``uniform`` and both ``corrected`` series follow the slope-2 guide.
  The script fails if either drops below order 1.9, or if ``orthogonal``
  or ``uncorrected`` drops below first order in L2.

Consequences for case setup
  The cases in ``assets/`` use uniform meshes, where ``Gauss linear
  orthogonal`` is exact. On meshes with refinement regions or surface
  refinement it is first-order accurate where levels meet, and the case
  runner logs a warning naming the ``laplacianSchemes`` and
  ``snGradSchemes`` entries concerned; use ``Gauss linear corrected`` with
  non-orthogonal correctors for second order there.

Run::

    uv run python validations/verification/spatial_order/run.py
