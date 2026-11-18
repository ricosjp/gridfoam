.. _contributor-adding-linear-solver:

Adding a linear solver or preconditioner
========================================

Linear solvers live in ``gridfoam.linalg``. They solve an assembled matrix
and return its solution and convergence record, leaving field updates to the
caller.

Implement the solver interface
------------------------------

Implement ``ILinearSolver.solve`` and ``solve_system`` from
``linalg/interfaces.py``. The first handles a field matrix; the second handles
one scalar component. Use ``solve_components`` in ``linalg/_components.py``
to share the component loop and differentiation behavior where appropriate.

Return a ``SolverPerformance`` with per-component ``ScalarPerformance``
records. Report initial and final normalized residuals, iteration counts,
convergence, and singularity consistently. Shared helpers in
``linalg/performance.py`` implement the norm and tolerance rules.

The default ``grad_mode`` is ``adjoint``. Preserve the transposed solve needed
by ``attach_adjoint``. Krylov solvers also support ``unrolled`` mode, which
records the iterations. Reject unsupported modes explicitly.

Connect configuration and construction
--------------------------------------

#. Add the serialized choice to ``SolverType`` in ``meta/enums.py``.
#. Add or extend a solver variant in ``meta/config/fvsolution.py`` and include
   it in parsing.
#. Implement the solver under ``linalg/``.
#. Construct it in ``linalg/solve.py``.
#. Check that ``SolverProvider`` can select it by field name, including
   ``Final`` entries.

For an external library such as PyAMG, convert to its required host format at
the library boundary. Return tensors with the original dtype, device, and
shape, and retain the implicit-adjoint path.

Add a preconditioner
--------------------

Implement ``IPreconditioner.apply`` and ``apply_transpose``. The transpose
method must apply the transpose of the actual preconditioning operation;
report unsupported transpose actions with ``NotImplementedError``.

Add its configuration choice and construction in
``linalg/preconditioner_factory.py``. Document matrix restrictions such as
symmetry or positive definiteness, and test the preconditioner through a
compatible solver.

Validate the result and gradient
--------------------------------

Compare small systems with an independent dense solution. Cover multiple
components, an already-converged initial guess, iteration limits, and the
transposed system. Check implicit gradients with respect to coefficients and
sources. If the solver supports unrolled differentiation, test that mode
separately.
