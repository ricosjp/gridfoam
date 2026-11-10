.. _user-numerical-validation:

Numerical validation
====================

The numerical tests check specific properties on controlled problems.
Reconstructing a linear field checks consistency; refining a mesh for a
curved solution checks convergence. The tests below also check whether
advection preserves mass and stays within the initial value bounds. Their
thresholds are defined in ``tests/integration/fv/``. For runnable benchmark
cases, concept diagrams, and reference comparisons, see
:doc:`../validations/index`.

Manufactured Poisson
--------------------

``test_spatial_convergence.py`` solves
:math:`-\nabla^2 q = 2\pi^2\sin(\pi x)\sin(\pi y)` on uniform and
centrally refined octrees. The cell-value error must converge
faster than the minimum order specified by the test. Face-flux errors must
also decrease, including at hanging faces;
the tests do not claim second-order interface gradients, wall shear, or
forces.

Scalar pulse advection
----------------------

``test_advection_bounds.py`` advects a compact pulse across a hanging
interface with Euler and deferred TVD. Upwind and TVD schemes must stay
bounded and conserve mass; linear interpolation provides a
comparison that is expected to overshoot. These checks apply to the tested
mesh, Courant number, and time scheme.

Run the tests
-------------

.. code-block:: console

   $ uv run pytest tests/integration/fv/test_spatial_convergence.py tests/integration/fv/test_advection_bounds.py -q

Temporal-order and harmonic-diffusion tests are separate. IBM accuracy,
force convergence, smooth multidimensional advection, and remesh
conservation are not covered here.
