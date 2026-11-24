.. _user-numerical-validation:

Numerical validation
====================

The verification scripts check specific properties on controlled problems
where the exact answer is known. Matching one analytical profile on one
mesh shows that a case is set up correctly; measuring how the error falls
as the mesh or time step is refined shows that the discretisation has the
order it claims. Each script raises ``SystemExit`` when a threshold is
missed. For the full list of benchmark cases, see
:doc:`../validations/index`.

Spatial order
-------------

:doc:`../validations/verification/spatial_order` solves a manufactured 3-D
Poisson problem on uniform meshes and on octrees with a refined box, and
the 2-D version on a refined one-cell-thick mesh. Uniform meshes are
second order. Where refinement levels meet, ``orthogonal`` and
``uncorrected`` ``snGrad`` are first order and ``corrected`` with
converged non-orthogonal correctors is second order, in 3-D and in 2-D.

Temporal order
--------------

:doc:`../validations/verification/temporal_order` integrates a diffusing
sine and compares against the exact solution of the spatially discrete
system, so only the time error remains. ``Euler`` is first order;
``backward`` and ``CrankNicolson`` are second order.

Convection
----------

:doc:`../validations/verification/advection` advects a smooth pulse and a
square wave on a uniform mesh. ``linear`` and ``linearUpwind`` are second
order on the smooth pulse; ``upwind`` and the TVD schemes stay within the
initial bounds of the square wave, and every scheme conserves the
transported amount.

Adjoint gradient
----------------

:doc:`../validations/verification/adjoint_gradient` compares the
fixed-point SIMPLE adjoint with central finite differences on a laminar
cavity. The mismatch falls as :math:`h^2` to below :math:`10^{-8}`.

Run the checks
--------------

.. code-block:: console

   $ uv run python validations/verification/spatial_order/run.py
   $ uv run python validations/verification/temporal_order/run.py
   $ uv run python validations/verification/advection/run.py
   $ uv run python validations/verification/adjoint_gradient/run.py

Not covered
-----------

Immersed-boundary accuracy, force convergence, convection across hanging
faces, pressure-velocity coupling order on refined meshes, and remesh
conservation are not verified by these scripts.
