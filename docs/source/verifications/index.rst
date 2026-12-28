Verification
============

Verification asks whether gridfoam solves its equations correctly.
Choose the property to test from the tables below. Each case gives the
setup, a plot with reading guidance and the thresholds checked by its
script. For comparisons with experiments, see :doc:`../validations/index`.

Run a check
-----------

Run a single module from the repository root or use the Make target
to run every verification.

.. code-block:: console

   $ uv run python -m verifications.order.spatial_order.run
   $ make verification

A failing check raises ``SystemExit``. See :doc:`../contributor_guide/documentation`
for how Sphinx refreshes the plots.

Reduced versions of the spatial and temporal orders, Kovasznay flow and
the autograd checks also run with pytest, in the test files of the
modules they exercise: ``tests/unit/fv/operators/test_laplacian.py``,
``test_ddt.py``, ``tests/integration/runner/test_flow_problem.py`` and
``tests/integration/algorithm/test_simple.py``. A change that lowers an
order therefore fails the test suite as well. The Kovasznay test is
marked ``slow`` and runs with ``make slow-test``.

Order of accuracy
-----------------

How fast the error falls as the mesh or the time step is refined.

.. list-table::
   :header-rows: 1
   :widths: 24 46 30

   * - Case
     - What it checks
     - Result
   * - :doc:`order/spatial_order`
     - Laplacian on uniform and 2:1 refined octrees, 3-D and 2-D
     - 2nd order; 1st next to 2:1 faces unless ``corrected``
   * - :doc:`order/temporal_order`
     - ``Euler``, ``backward``, ``CrankNicolson`` on a diffusing sine
     - 1st, 2nd, 2nd order
   * - :doc:`order/taylor_green`
     - PISO and PIMPLE on decaying vortices, periodic mesh
     - 2nd order in space; formal order in time
   * - :doc:`order/navier_stokes_refined`
     - Full SIMPLE on Kovasznay flow with a refined box
     - 2nd order; 2nd next to 2:1 faces with ``corrected``
   * - :doc:`order/immersed_boundary`
     - Plane and curved immersed walls, every region solved
     - Velocity 2nd, wall shear 1st, heat rate 2nd order

.. toctree::
   :hidden:

   order/spatial_order
   order/temporal_order
   order/taylor_green
   order/navier_stokes_refined
   order/immersed_boundary

Schemes
-------

Convection and interpolation schemes: accuracy, boundedness and
conservation.

.. list-table::
   :header-rows: 1
   :widths: 24 46 30

   * - Case
     - What it checks
     - Result
   * - :doc:`schemes/advection`
     - Smooth pulse and square wave on a uniform mesh, every scheme
     - Formal orders; TVD schemes bounded; total conserved
   * - :doc:`schemes/advection_refined`
     - The same profiles crossing a refined box
     - As accurate as uniform; conservative; ``vanLeer`` overshoots 0.2 %
   * - :doc:`schemes/divergence_example`
     - OpenFOAM ``divergenceExample``: a sharp front, all schemes
     - Limited schemes keep the front sharp and bounded
   * - :doc:`schemes/weighted_flux_example`
     - OpenFOAM ``weightedFluxExample``: conduction across a
       :math:`10^6` diffusivity jump
     - ``harmonic`` exact to :math:`10^{-5}`; better than ``linear``

.. toctree::
   :hidden:

   schemes/advection
   schemes/advection_refined
   schemes/divergence_example
   schemes/weighted_flux_example

Analytical solutions
--------------------

Complete solves compared with closed-form solutions.

.. list-table::
   :header-rows: 1
   :widths: 24 46 30

   * - Case
     - What it checks
     - Result
   * - :doc:`analytical/couette`
     - Viscous Laplacian between a moving and a fixed wall
     - Linear profile to machine precision
   * - :doc:`analytical/poiseuille`
     - Pressure gradient against viscosity in a channel
     - Parabolic profile
   * - :doc:`analytical/poisson`
     - Scalar Laplacian with a manufactured source
     - Sine solution
   * - :doc:`analytical/diffusion`
     - Transient scalar diffusion
     - Exponential decay of each mode
   * - :doc:`analytical/stokes_first`
     - Impulsively started plate
     - erfc profiles in time
   * - :doc:`analytical/stokes_second`
     - Oscillating plate
     - Stokes wave: decay and phase lag
   * - :doc:`analytical/kovasznay`
     - Steady Navier–Stokes with convection
     - 2nd order; error :math:`3\times10^{-3}` on :math:`48\times64`
   * - :doc:`analytical/conduction`
     - Energy equation between isothermal walls
     - Linear temperature to machine precision
   * - :doc:`analytical/wall_htc`
     - Heat-transfer-coefficient wall condition
     - Linear temperature to :math:`10^{-8}`
   * - :doc:`analytical/power_law`
     - Power-law viscosity in a channel
     - Within 0.02 of the exact profile
   * - :doc:`analytical/cross_power_law`
     - Cross-power-law viscosity in a channel
     - Within 0.01 of the exact profile
   * - :doc:`analytical/herschel_bulkley`
     - Yield-stress fluid: plug and sheared layers
     - Within 0.05 of the exact profile

.. toctree::
   :hidden:

   analytical/couette
   analytical/poiseuille
   analytical/poisson
   analytical/diffusion
   analytical/stokes_first
   analytical/stokes_second
   analytical/kovasznay
   analytical/conduction
   analytical/wall_htc
   analytical/power_law
   analytical/cross_power_law
   analytical/herschel_bulkley

Consistency
-----------

Results that must not depend on a numerical choice, or must keep a
property when the mesh changes.

.. list-table::
   :header-rows: 1
   :widths: 24 46 30

   * - Case
     - What it checks
     - Result
   * - :doc:`consistency/relaxation`
     - The converged SIMPLE solution against the relaxation factors
     - Pressure factor and SIMPLEC: no change; momentum factor: 6–8 %
       of the discretization error
   * - :doc:`consistency/remesh_transfer`
     - Field values copied to a new mesh when a refined box moves
     - Constants and bounds kept; total changes at 1st order, without
       accumulating
   * - :doc:`consistency/wall_offset`
     - Wall functions where an immersed wall cuts the first cell
     - Centerline :math:`u^+`, :math:`T^+` move by less than 2

.. toctree::
   :hidden:

   consistency/relaxation
   consistency/remesh_transfer
   consistency/wall_offset

Gradients
---------

Derivatives for sensitivity analysis and optimization, compared with
finite differences.

.. list-table::
   :header-rows: 1
   :widths: 24 46 30

   * - Case
     - What it checks
     - Result
   * - :doc:`gradients/adjoint_gradient`
     - Fixed-point adjoint of laminar SIMPLE
     - Agrees to :math:`10^{-8}`
   * - :doc:`gradients/gradients`
     - Autograd through heat and buoyancy (SIMPLE) and through PISO
     - Agrees to :math:`10^{-7}` or better with tight solver tolerances

.. toctree::
   :hidden:

   gradients/gradients
   gradients/adjoint_gradient
