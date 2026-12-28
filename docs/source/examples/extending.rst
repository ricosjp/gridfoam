Extending gridfoam
==================

``examples/extending`` holds one small example per extension point: a
custom equation, boundary condition, discretization scheme, preconditioner,
turbulence closure, flow algorithm, physics module, region and snapshot
writer. Its ``README.md`` maps each to the layer it plugs into and the call
that receives it, and ``tests/integration/examples`` runs each on a small
grid.

``examples/extending/custom_equation`` reads a YAML case and builds the
grid, then assembles a Poisson equation and its linear solver in Python.
The equation class supplies the manufactured source. The script uses
``make_solver`` to build the solver from the ``fvSolution`` entry for ``psi``.
The script writes ``solution.png`` and a VTK collection under ``outputs/``.

.. code-block:: console

   $ uv run python -m examples.extending.custom_equation.run


Inspect the centerline of the solution, then compare the source and
boundary conditions with :doc:`../verifications/analytical/poisson`.
For a guide to implementing an extension, see
:doc:`../contributor_guide/extending/index`.
