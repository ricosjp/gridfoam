.. _contributor-extending:

Extending gridfoam
==================

Pick the page that matches the change you are making. Each page explains the relevant
interface, how to connect the implementation, and what to test.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Task
     - Page
   * - Add or change a YAML option
     - :doc:`configuration`
   * - Add a boundary condition
     - :doc:`adding_boundary_condition`
   * - Add an FV operator or scheme
     - :doc:`adding_fv_scheme`
   * - Add a transport or turbulence model
     - :doc:`adding_model`
   * - Add a linear solver
     - :doc:`adding_linear_solver`
   * - Add a pressure--velocity algorithm
     - :doc:`adding_algorithm`

These pages cover changes inside the package. To try an extension from
user code first, ``examples/extending`` holds one runnable example per
interface: a custom equation, boundary condition, scheme, preconditioner,
turbulence closure, flow algorithm, physics module, region and snapshot
writer. ``Runner.prepare(scheme=..., solution=..., modules=...,
algorithm_factory=..., boundary_conditions=...)`` plugs a discretisation,
solver provider, physics module, flow algorithm or boundary condition into
a case before its models are assembled; the algorithm factory and the
boundary conditions are applied again after every remesh. ``Runner.from_config(config,
regions=...)`` names Python regions for ``regionStatistics``.

For package ownership and dependency rules, see
:doc:`../architecture/guidelines`.

.. toctree::
   :maxdepth: 1
   :hidden:

   configuration
   adding_boundary_condition
   adding_fv_scheme
   adding_model
   adding_linear_solver
   adding_algorithm
