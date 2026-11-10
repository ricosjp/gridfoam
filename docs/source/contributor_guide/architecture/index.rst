.. _architecture:

Architecture
============

gridfoam separates the data used by a simulation from the numerical operations
that update it. Grids and fields hold geometry and physical values; operators
assemble equations; physical models and coupling algorithms decide which
equations to solve. The runner connects these parts to a YAML case and output.

A simulation follows this path:

#. ``Runner.from_config`` validates the case settings.
#. ``Runner.prepare`` builds the mesh, fields, models, and coupling algorithm.
#. Optional potential-flow initialization supplies initial velocity and flux.
#. ``Runner.iterate`` advances time or SIMPLE iterations and collects results.
#. The writer saves snapshots and converts the completed series to VTK.

For a Python entry point, see :doc:`../../api_reference/runner`. To change
an implementation, first find its owning package, then check the shared data
contracts and dependency rules below.

.. toctree::
   :maxdepth: 1

   packages
   data_contracts
   guidelines
