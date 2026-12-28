.. _architecture-packages:

Packages
========

Use this map to find the code responsible for a change. All package names
below are relative to ``src/gridfoam/``.

Configuration and data
----------------------

``meta`` defines configuration models, serialized choices, field names, and
term names. YAML validation lives in ``meta/config/``, split by the part of
the case it describes.

``core`` holds grid interfaces and cell, face, and boundary fields. These
objects describe geometry and values without deciding how a simulation
advances. Grid-derived caches live with the grid.

``boundary`` constructs and evaluates boundary conditions. Basic, flow,
thermal, and wall conditions live under ``boundary/conditions/``. Evaluation
produces the values and coefficients used by the numerical operators.

Numerical methods
-----------------

``fv`` contains finite-volume operators, interpolation, and ``FvMatrix``.
``FvDiscretization`` connects validated scheme selections to its ``fvc``
(explicit evaluation) and ``fvm`` (matrix assembly) interfaces.

``linalg`` solves the assembled linear systems. It owns preconditioners,
solver selection, residual records, and the implicit adjoint of a linear solve.

``equation`` composes term matrices and manages relaxation and solving.
``IEquation`` is the interface for an equation: it corrects its unknown and
assembles named term matrices from a ``TimeLevel``, whose ``ddt`` method
applies the step width, local time steps and history of the unknown. ``WeightedEquation`` holds one, applies the
operator weights, relaxes and calls the configured linear solver.

Physics and coupling
--------------------

``physics`` groups models by domain: ``flow`` for momentum and viscosity,
``turbulence`` for closures and transported turbulence fields, and ``heat``
for temperature, buoyancy, and radiation. Models use the numerical layers
to assemble and solve their equations.

``algorithm`` coordinates those models. Its SIMPLE, PISO, and PIMPLE drivers
share stages under ``algorithm/coupling/``. Pressure, flux, Courant-number,
and wall-distance helpers live under ``algorithm/support/``. Potential-flow
initialization also belongs to this package.

``adjoint`` provides fixed-point adjoint methods and replayable problem
adapters. This is separate from the linear-solve adjoint in ``linalg``.

Running and observing a case
----------------------------

``runner`` loads a case, builds the mesh and fields, advances the simulation,
and schedules output. Each stage reads a frozen ``SimulationState`` and returns
a new one. ``Simulation.step`` stores the updated state for the next step and
returns a ``StepResult`` for observation and output. The runner also rebuilds
the simulation after remeshing and supports differentiable flow problems.

``post`` evaluates diagnostics, forces, and statistics over selected regions.
``io`` reads and writes snapshots and converts them to VTK. ``utils`` contains
shared dimension, broadcasting, and numerical helpers.

See :doc:`guidelines` for dependency rules and :doc:`../extending/index`
for the steps involved in adding a feature.
