.. _user-configuration:

Configuration
=============

A case is a YAML file describing the mesh, fields, numerical methods, and
output. Start with a working case from ``examples/`` or ``assets/`` and change
one part at a time. The runner validates the file as
:class:`~gridfoam.meta.config.GridfoamConfig` before building the mesh.

Paths inside the YAML are relative to the working directory. Run bundled
cases from the repository root so that geometry and output paths resolve as
intended.

Choose a starting point
-----------------------

Use ``examples/cavity/gridfoam/case.yaml`` for a transient flow or
``examples/optimize/lid_velocity/case.yaml`` for a small steady case on
CPU. In a copy, set ``simulator.device`` and choose a fresh
``simulator.control.output.output_dir``. Try changing ``writeInterval``
first. This changes which steps you save while leaving the calculation
unchanged for ``writeControl: timeStep``.

The two main blocks are ``fluxel`` for geometry and ``simulator`` for the
calculation. The following pages show excerpts to merge into a complete
case. Keep the surrounding YAML keys and indentation.

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - Task
     - Where to edit
   * - :doc:`configuration/mesh`
     - ``fluxel``
   * - :doc:`configuration/fields`
     - ``simulator.conditions``
   * - :doc:`configuration/time`
     - ``simulator.control``
   * - :doc:`configuration/models`
     - ``simulator.properties`` and ``simulator.equations``
   * - :doc:`configuration/methods`
     - ``simulator.fvSchemes`` and ``simulator.fvSolution``
   * - :doc:`configuration/convergence`
     - ``simulator.fvSolution.solvers`` and the coupling algorithm

.. toctree::
   :hidden:

   configuration/mesh
   configuration/fields
   configuration/time
   configuration/models
   configuration/methods
   configuration/convergence

Check a case before running
---------------------------

Some bundled files include a top-level ``version`` entry. The current loader
ignores this entry. The installed configuration models define the
accepted settings.

Validation rejects unknown keys in boundary conditions, coupling
algorithms, solver settings, relaxation factors and output settings. Use
``PIMPLE.nOuterCorrectors`` for outer iterations and
``control.output.overwrite_file`` for output replacement. Top-level
helper variables for YAML anchors are still accepted.

See :doc:`../api_reference/meta` for the Python models and
:doc:`../contributor_guide/extending/configuration` to add an option.
