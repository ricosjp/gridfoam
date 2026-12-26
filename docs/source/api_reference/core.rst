.. _api-core:

Grids and fields
================

The core types describe mesh geometry and cell, face, and boundary data.
See :doc:`../contributor_guide/architecture/data_contracts` for tensor shapes
and the relationships between these objects.

Field types
-----------

.. currentmodule:: gridfoam.core.fields

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   CellField
   FaceField
   BoundaryField
   BoundaryEvaluation
   CellFieldTransfer

Field transfer
--------------

.. currentmodule:: gridfoam.core.fields

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   transfer_cell_fields

Grid interface
--------------

.. currentmodule:: gridfoam.core.grid.interfaces

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   IGrid

Axis-projected grid
-------------------

.. currentmodule:: gridfoam.core.grid.axis_projected

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   AxisProjectedGrid

For an existing grid, follow ``grid.intersections`` to the fixed face
selection and ``grid.wall_geometry`` to the wall distances and normals.
Use ``grid.with_wall_geometry(walls)`` to evaluate new wall tensors for
that selection. A different intersection order requires a new grid.

.. currentmodule:: gridfoam.core.grid.axis_geometry

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   AxisIntersections
   AxisSide
   AxisWallGeometry
   AxisWallSide

Field names
-----------

.. currentmodule:: gridfoam.meta.field_names

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   field_name
   div_field_name
   viscous_stress_name

Physical dimensions
-------------------

.. currentmodule:: gridfoam.utils.dimensions

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   to_dimensions
   assert_compatible
