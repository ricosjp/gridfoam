.. _user-numerical-validation:

Numerical accuracy and limitations
==================================

Start with the quantity you care about. Repeat the calculation on a finer
grid or with a smaller time step and compare that quantity. A low solver
residual alone cannot tell you how much the grid affects the result.

* **Verification** asks whether the code solves its equations correctly.
  :doc:`../verifications/index` compares results with analytical solutions,
  expected convergence rates, conservation properties and derivatives.
* **Validation** asks how well a model and setup represent a physical flow.
  :doc:`../validations/index` compares simulations with experiments,
  correlations and published benchmarks.

Choose a scheme
---------------

.. list-table::
   :header-rows: 1
   :widths: 29 71

   * - What matters
     - What the tests show
   * - Spatial accuracy
     - On the tested uniform grids the Laplacian is second order.
       Near a 2:1 refinement interface, use ``corrected`` with converged
       non-orthogonal corrections to recover second order. ``orthogonal``
       and ``uncorrected`` give first order there. See
       :doc:`../verifications/order/spatial_order` and
       :doc:`../verifications/order/navier_stokes_refined`.
   * - Time accuracy
     - ``Euler`` gives first order. ``backward`` and ``CrankNicolson``
       give second order in the :doc:`diffusion test
       <../verifications/order/temporal_order>`. The
       :doc:`vortex test <../verifications/order/taylor_green>` checks
       ``Euler`` and ``backward`` with PISO and PIMPLE.
   * - Smooth or sharp profiles
     - ``linear`` and ``linearUpwind`` give second order on a smooth pulse.
       For a sharp front, check for overshoot. ``upwind`` and
       ``limitedLinear`` preserve bounds in the
       :doc:`uniform <../verifications/schemes/advection>` and
       :doc:`refined <../verifications/schemes/advection_refined>` tests.
   * - Steady convergence
     - In :doc:`../verifications/consistency/relaxation` the change from
       varying momentum relaxation was 6–8% of the discretization error.
       Pressure relaxation and SIMPLEC left the solution unchanged.

See :doc:`configuration/methods` to set schemes and
:doc:`configuration/convergence` to set stopping criteria.

Check boundaries and changes of grid
------------------------------------

**Wall quantities can converge more slowly than velocity.** In the
:doc:`immersed wall test <../verifications/order/immersed_boundary>`,
velocity near a plane wall is second order and shear stress on each side
is first order. The two shear errors largely cancel in the total. For the
curved wall on a uniform grid, the field converges at about order 1.6
and the integrated heat rate at order 2. Across a 2:1 transition the
heat-rate order falls to 1.13 with the orthogonal stencil.

**Monitor totals across a remesh.** The
:doc:`transfer test <../verifications/consistency/remesh_transfer>`
preserves constants and bounds. The total changes by an amount first
order in cell size. Repeating the same round trip produced no additional
drift in that test. A moving grid also restarts time histories.
The :doc:`moving wall check <../verifications/consistency/moving_wall>`
measures fluxes and forces after each transfer and again after PISO.

Check gradients
---------------

Compare a scalar objective with a finite difference on a small case.
The :doc:`unrolled tests <../verifications/gradients/gradients>` check
SIMPLE with heat and a transient PISO case. The
:doc:`steady adjoint test <../verifications/gradients/adjoint_gradient>`
checks laminar SIMPLE. Its best relative mismatch is about
:math:`10^{-8}` or smaller. The :doc:`force check <../verifications/gradients/forces>`
covers the viscosity dependence of wall drag and lift. These tests do
not establish gradients for turbulence models.

Choose a benchmark
------------------

Match the quantity, geometry and flow regime to your case. For example,
the :doc:`shedding cylinder <../validations/flow/cylinder_shedding>` at
Reynolds number 100 predicts a Strouhal number of 0.165 against 0.164,
while mean drag and lift amplitude are about 9% low. Agreement in
frequency alone would miss the force error.

The :doc:`Ahmed body comparison <../validations/flow/ahmed_body>` shows
why a steady force history alone cannot establish accuracy.

Each case page gives the results, assumptions and command
to reproduce the result. Start with one comparison before running the
full suite.
