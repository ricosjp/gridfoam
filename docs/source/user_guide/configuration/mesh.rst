.. _user-mesh:

Mesh and geometry
=================

Set the physical extent in ``fluxel.domain`` and the number of root
cells along each axis in ``root_resolution``. For a uniform grid,
divide the length along each axis by the corresponding cell count
to obtain the spacing.

Uniform cavity
--------------

.. literalinclude:: ../../../../examples/cavity/gridfoam/case.yaml
   :language: yaml
   :start-at: fluxel:
   :end-before: simulator:

The cavity has 20 by 20 cells across the flow and one cell through its
thickness. Its x and y spacings are both 0.005. To double the resolution
in the plane, change ``root_resolution`` to ``[40, 40, 1]``. Keep the front
and back patches ``empty`` for every field in this two-dimensional case.
When refining a transient calculation, also review the :doc:`time` settings.

Refine near an immersed surface
-------------------------------

The cylinder case supplies an STL surface and a refinement box around the
cylinder and its wake.

.. literalinclude:: ../../../../examples/cylinder/gridfoam/case.yaml
   :language: yaml
   :start-at: target_level:
   :end-before: simulator:
   :dedent: 2

Set ``mesh_path`` relative to the working directory. Each entry in
``refinement_regions`` specifies opposite corners and a refinement level.
Check the treatment of faces between refinement levels in
:doc:`../numerical_validation`. Use ``ibm_type: axis_projected`` with
the runner. The case schema also describes ghost-cell grids, which
the runner currently rejects.

Moving boundaries
-----------------

Motion defaults to ``static``. Set ``motion: dynamic`` and supply the
motion in a Python callback. The :ref:`moving-boundaries` examples show
when to keep a fixed refined corridor and when to move the refinement
region with the body. Remeshing transfers field values and restarts
time histories. See :doc:`methods` for the effect on time accuracy.
