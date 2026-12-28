.. _user-fields:

Fields and boundaries
=====================

Define an initial value, physical dimensions and patch conditions for
each field under ``simulator.conditions``. The cavity velocity field is
a useful example.

.. literalinclude:: ../../../../examples/cavity/gridfoam/case.yaml
   :language: yaml
   :start-after: conditions:
   :end-before: p:
   :dedent: 4

To change the lid speed, edit the first component of
``U.boundary.movingWall.value``. The key ``movingWall`` groups conditions.
The entry in ``patches`` identifies the actual mesh boundary, here
``domain:yPlus``. Use that patch name when varying the velocity from Python.

Use numbers for scalar fields, three-element lists for vectors, and nested
lists for tensors. For example, scalar pressure uses ``internal: 0.0``
and velocity uses ``internal: [0.0, 0.0, 0.0]``. A one-element list such as
``[0.0]`` is not a scalar.

Each boundary entry has a type and a ``patches`` list. Domain patch names
include ``domain:xMinus`` and ``domain:xPlus``. Aliases such as ``x_minus``
and ``x_plus`` are also accepted. Immersed surfaces can use custom names.

Choose a boundary condition
---------------------------

* ``noSlip`` sets the velocity to zero on a stationary wall.
* ``empty`` marks the two sides of an unused dimension in a 2-D case.
* ``fixedValue`` prescribes a value on both inflow and outflow.
* ``zeroGradient`` uses the adjacent cell value at the boundary.
* ``fixedGradient`` extrapolates from the adjacent cell using a prescribed
  normal gradient. On an immersed wall the gradient is normal to the wall.
  Each cut face takes its component along the face axis.
* ``inletOutlet`` prescribes a value on reverse inflow and uses zero gradient
  on outflow.

For axis-projected immersed boundaries, a fixed-value face sufficiently close
to a cell center constrains that cell directly. The algorithms preserve the
value during velocity and pressure updates. This requires no extra YAML
setting. See :ref:`architecture-data-contracts` for the geometric criterion
and accuracy limits.
