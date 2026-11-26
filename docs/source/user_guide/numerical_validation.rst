.. _user-numerical-validation:

Numerical validation
====================

The verification scripts check specific properties on controlled problems
where the exact answer is known. Matching one analytical profile on one
mesh shows that a case is set up correctly; measuring how the error falls
as the mesh or time step is refined shows that the discretisation has the
order it claims. Each script raises ``SystemExit`` when a threshold is
missed. For the full list, see :doc:`../verifications/index`; comparisons
with experiments and published benchmarks are in :doc:`../validations/index`.

Spatial order
-------------

:doc:`../verifications/order/spatial_order` solves a manufactured 3-D
Poisson problem on uniform meshes and on octrees with a refined box, and
the 2-D version on a refined one-cell-thick mesh. Uniform meshes are
second order. Where refinement levels meet, ``orthogonal`` and
``uncorrected`` ``snGrad`` are first order and ``corrected`` with
converged non-orthogonal correctors is second order, in 3-D and in 2-D.

Temporal order
--------------

:doc:`../verifications/order/temporal_order` integrates a diffusing
sine and compares against the exact solution of the spatially discrete
system, so only the time error remains. ``Euler`` is first order;
``backward`` and ``CrankNicolson`` are second order.

Convection
----------

:doc:`../verifications/schemes/advection` advects a smooth pulse and a
square wave on a uniform mesh. ``linear`` and ``linearUpwind`` are second
order on the smooth pulse; ``upwind`` and the TVD schemes stay within the
initial bounds of the square wave, and every scheme conserves the
transported amount.

Transient solvers and refined meshes
------------------------------------

:doc:`../verifications/order/taylor_green` runs decaying vortices on
a periodic mesh: second order in space, and PISO and PIMPLE reach first
order with ``Euler`` and second with ``backward``.
:doc:`../verifications/order/navier_stokes_refined` solves Kovasznay
flow with a refined box: next to 2:1 faces the velocity is first order
with ``orthogonal`` and second with ``corrected``.
:doc:`../verifications/schemes/advection_refined` carries profiles
across 2:1 faces: conservative, as accurate as on a uniform mesh, and
bounded for ``upwind`` and ``limitedLinear``.
:doc:`../verifications/consistency/remesh_transfer` shows that remeshing
keeps constants and bounds but changes totals at first order, without
accumulating over repeated remeshes.

Immersed boundary
-----------------

:doc:`../verifications/order/immersed_boundary` solves problems with
exact solutions in every region an immersed surface cuts off. Velocity
next to a plane wall is second order wherever the wall sits; the wall
shear stress on each side is first order, and the two sides' errors
largely cancel in the patch total. Curved walls give an order of about
1.6 for the field and 2 for the integrated heat rate.

Relaxation
----------

:doc:`../verifications/consistency/relaxation` converges Kovasznay flow
with different relaxation factors. The pressure factor and SIMPLEC do not
move the solution; the momentum factor moves it by 6–8 % of the
discretisation error, a share that falls with the mesh.

Gradients
---------

:doc:`../verifications/gradients/gradients` checks autograd through
SIMPLE with heat transfer and buoyancy, and through PISO, against finite
differences; linear solves must be converged tightly for the gradients to
be exact. Turbulence models have no differentiable path.

Adjoint gradient
----------------

:doc:`../verifications/gradients/adjoint_gradient` compares the
fixed-point SIMPLE adjoint with central finite differences on a laminar
cavity. The mismatch falls as :math:`h^2` to below :math:`10^{-8}`.

Run the checks
--------------

.. code-block:: console

   $ uv run python verifications/order/spatial_order/run.py
   $ uv run python verifications/order/temporal_order/run.py
   $ uv run python verifications/schemes/advection/run.py
   $ uv run python verifications/order/immersed_boundary/run.py
   $ uv run python verifications/consistency/relaxation/run.py
   $ uv run python verifications/order/navier_stokes_refined/run.py
   $ uv run python verifications/schemes/advection_refined/run.py
   $ uv run python verifications/order/taylor_green/run.py
   $ uv run python verifications/consistency/remesh_transfer/run.py
   $ uv run python verifications/gradients/gradients/run.py
   $ uv run python verifications/gradients/adjoint_gradient/run.py

Not covered
-----------

Turbulence models are not differentiable, and transient force histories
are checked only for the shedding cylinder
(:doc:`../validations/flow/cylinder_shedding`).
