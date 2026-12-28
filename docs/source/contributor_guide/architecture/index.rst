.. _architecture:

Architecture
============

Use the package diagram to choose where a change belongs. The other
two diagrams trace a simulation through one step. For a Python example,
see :doc:`../../user_guide/usage`.

.. _package-layers:

Which packages can I import?
----------------------------

Read down the rows. A package can import any layer below it.
Packages in the same row are independent. For example, ``physics`` can
use ``equation``, and ``algorithm`` decides when to call ``physics``.

.. image:: /_static/architecture-layers.svg
   :alt: Imports run from runner down through adjoint and post, algorithm, physics, equation, linalg, fv and boundary and io, core, meta and utils.
   :width: 100%

See :doc:`packages` for the responsibilities of each module and
:doc:`guidelines` for import rules and the type-only exception.

When does a step reach the caller?
----------------------------------

``Runner.run()`` consumes ``Runner.iterate()`` and returns its last result.
The iterator yields each completed step after diagnostics and any scheduled
write. The default writer converts snapshots to VTK on normal completion.

.. image:: /_static/architecture-execution.svg
   :alt: Start the writer, then repeat the optional callback, time advance, step, diagnostics, scheduled write and yield. Finish the writer when the loop ends.
   :width: 100%

See :doc:`execution` to trace the calls, including user equations and the
flow updates shared with differentiable solves.

What changes during a coupled step?
-----------------------------------

``Simulation.step()`` supplies the current state to ``CaseAdvance``.
For coupled flow, ``FlowAdvance`` selects the fields for the algorithm
and merges its result back into the case state. The diagram follows
this flow update. Additional equations may run around it.

.. image:: /_static/architecture-state.svg
   :alt: The flow algorithm updates a CouplingState. Simulation.step stores the new SimulationState and returns a StepResult.
   :width: 100%

The simulation keeps histories and model state for the next step. The
caller receives a result for observation. Both objects can share field
tensors. See :doc:`data_contracts` before changing how fields are stored.

.. toctree::
   :maxdepth: 1
   :hidden:

   packages
   execution
   data_contracts
   guidelines
   interfaces
