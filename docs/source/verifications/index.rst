Verification
============

Start with a property you need to trust. For example, the
:doc:`Poiseuille profile <analytical/poiseuille>` tests the viscous
operator, while :doc:`mesh refinement <order/spatial_order>` shows how
errors change near grid transitions. A measured order applies to the
listed meshes, schemes and boundary conditions.

See :doc:`../examples/index` to run a simulation and
:doc:`../validations/index` to compare a prediction with published data.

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
     - Velocity order above 1.8 in space, expected time orders
   * - :doc:`order/navier_stokes_refined`
     - Full SIMPLE on Kovasznay flow with a refined box
     - 2nd order; 2nd next to 2:1 faces with ``corrected``
   * - :doc:`order/immersed_boundary`
     - Plane and curved immersed walls, every region solved
     - Plane shear 1st order. Heat-rate order 2.01 uniform, 1.13 refined
   * - :doc:`order/abc`
     - Periodic 3-D ABC flow with coupled grid and time refinement
     - Observed orders of 2.15 for velocity and 2.74 for pressure

.. toctree::
   :caption: Order of accuracy
   :hidden:

   order/spatial_order
   order/temporal_order
   order/taylor_green
   order/navier_stokes_refined
   order/immersed_boundary
   order/abc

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
   :caption: Schemes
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
   * - :doc:`analytical/radiation`
     - P1 incident radiation with prescribed temperature
     - Maximum normalized error falls at order 1.97 on the finest pair

.. toctree::
   :caption: Analytical solutions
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
   analytical/radiation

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
   * - :doc:`consistency/moving_wall`
     - Uniform flow through 20 wall translations and PISO steps
     - Pressure converges and loads stay below 1e-7 at both stages

.. toctree::
   :caption: Consistency
   :hidden:

   consistency/relaxation
   consistency/remesh_transfer
   consistency/wall_offset
   consistency/moving_wall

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
     - Relative gap about :math:`10^{-8}` or smaller
   * - :doc:`gradients/gradients`
     - Autograd through heat and buoyancy (SIMPLE) and through PISO
     - Agrees to :math:`10^{-7}` or better with tight solver tolerances
   * - :doc:`gradients/forces`
     - Wall drag and lift differentiated with respect to viscosity
     - Relative gaps below 1e-10 for both components

.. toctree::
   :caption: Gradients
   :hidden:

   gradients/gradients
   gradients/adjoint_gradient
   gradients/forces

Run a check
-----------

Run a single module from the repository root or use the Make target
to run every verification.

.. code-block:: console

   $ uv run python -m verifications.order.spatial_order.run
   $ make verification

A failing check raises ``SystemExit``. See :doc:`../contributor_guide/documentation`
for how Sphinx refreshes the plots.
