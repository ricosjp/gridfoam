.. _api-pre-post-io:

Diagnostics and output
======================

The runner records diagnostics and field snapshots during a simulation.
On normal completion it converts the saved mesh and fields to VTK. Use
``export_snapshots`` to convert an existing snapshot series separately.
Potential-flow initialization is documented with the :doc:`algorithms`.

Diagnostics
-----------

.. currentmodule:: gridfoam.post.diagnostics

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   DiagnosticsCollector

Forces
------

.. currentmodule:: gridfoam.post.forces

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   ForceEvaluator

Region statistics
-----------------

.. currentmodule:: gridfoam.post.regions

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   RegionEvaluator
   BoxRegion
   MaskRegion

Snapshot data
-------------

.. currentmodule:: gridfoam.io

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   FieldSnapshot

Read and write snapshots
------------------------

.. currentmodule:: gridfoam.io

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   read_field_snapshot
   read_snapshot_series
   write_field_snapshot
   write_fluxel_mesh_snapshot

Convert to VTK
--------------

.. currentmodule:: gridfoam.io

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   export_snapshots
