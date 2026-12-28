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
* ``slip`` removes the wall-normal velocity and retains tangential motion.
* ``empty`` marks the two sides of an unused dimension in a 2-D case.
* ``fixedValue`` prescribes a value on both inflow and outflow.
* ``zeroGradient`` uses the adjacent cell value at the boundary.
* ``fixedGradient`` extrapolates from the adjacent cell using a prescribed
  normal gradient. On an immersed wall the gradient is normal to the wall.
  Each cut face takes its component along the face axis.
* ``fixedFluxPressure`` sets the pressure gradient needed to match the
  boundary velocity flux in the pressure correction.
* ``totalPressure`` sets the kinematic pressure to the specified total
  pressure, subtracting :math:`|U|^2/2` on inflow.
* ``calculated`` stores a face value for a derived field. It cannot supply
  coefficients for an implicit equation.

For axis-projected immersed boundaries, a fixed-value face sufficiently close
to a cell center constrains that cell directly. The algorithms preserve the
value during velocity and pressure updates. This requires no extra YAML
setting. See :ref:`architecture-data-contracts` for the geometric criterion
and accuracy limits.

.. _user-open-boundaries:

Handle reverse flow at an outlet
--------------------------------

The sign of the outward flux ``phi`` is evaluated **per face**. A single
patch can contain both inflow and outflow. Choose a velocity condition
according to what you know about the incoming flow.

.. list-table::
   :header-rows: 1
   :widths: 41 34 25

   * - Velocity condition
     - Inflow (:math:`\phi < 0`)
     - Outflow or zero flux
   * - ``inletOutlet``
     - Prescribe all components of ``value``.
     - Copy the adjacent velocity.
   * - ``pressureInletOutletVelocity``
     - Prescribe the tangential part of ``value`` (default zero).
       Copy the normal velocity from the adjacent cell.
     - Copy the adjacent velocity.

For example, this entry under ``U.boundary`` permits pressure-driven
backflow normal to the outlet.

.. code-block:: yaml

   outlet:
     type: pressureInletOutletVelocity
     patches: ["domain:xPlus"]

Both velocity conditions suppress the transient flux correction
(``ddtCorr``). In a region that needs flux balancing, ``adjustPhi`` can
rescale positive outflow on ``inletOutlet`` and ``zeroGradient``. It leaves
``pressureInletOutletVelocity`` unchanged. An imbalance with no adjustable
outflow raises a continuity error.

Scalar ``inletOutlet`` also selects the prescribed value on inflow.
For pressure, see :ref:`user-pressure-references` before using an outlet
that can switch to zero gradient.

Translate OpenFOAM patch settings
----------------------------------

Use the following keys inside each Gridfoam boundary entry. Unknown
keys fail validation. Gridfoam selects the coupling flux internally.

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Condition
     - OpenFOAM v2412
     - Gridfoam YAML
   * - ``inletOutlet``
     - ``inletValue``
     - ``value``
   * - ``pressureInletOutletVelocity``
     - ``tangentialVelocity``
     - ``value`` (optional)
   * - ``fixedGradient``
     - ``gradient``
     - ``value``
   * - ``totalPressure``
     - ``p0``
     - ``value``

For turbulence, ``kqRWallFunction`` applies a zero gradient to ``k``.
Check the :ref:`wall-function comparison <wall-model-choices>` for the
wall laws, averaging distances and available parameters of the other
turbulence and thermal conditions.

.. _user-heat-boundaries:

Set wall heat input and radiation
---------------------------------

For ``T``, use ``externalWallHeatFluxTemperature`` with one of three modes.
Each input is a constant scalar.

* ``flux`` takes heat flux ``q`` in W/m².
* ``power`` distributes ``Q`` in W over the wall area **of each patch
  side**. An immersed plane with two active sides and ``Q: 10`` receives
  10 W per side, or 20 W total. Use ``Q: 5`` for 10 W split equally.
* ``coefficient`` takes ``h`` in W/(m² K) and ambient temperature ``Ta`` in K.
  Optional ``thicknessLayers`` and ``kappaLayers`` specify paired layer
  thicknesses and conductivities. Ambient radiation uses ``emissivity``,
  which defaults to zero here.

For the P1 incident radiation field ``G``, ``MarshakRadiation`` defaults to
``emissivity: 1``. Setting it to zero gives zero normal gradient. Both
emissivities and both relaxation factors must lie in [0, 1].

Relaxation on ``externalWallHeatFluxTemperature`` defaults to one.

* ``qrRelaxation`` weights the new radiative flux. The previous relaxed
  flux starts at zero. For a constant 100 W/m² and weight 0.5, successive
  corrections use 50, 75 and 87.5 W/m².
* ``relaxation`` weights the new value fraction and reference temperature
  in every mode. The initial state fixes the wall at its starting
  temperature. Zero holds that initial value. For weights strictly
  between zero and one, ``flux`` and ``power`` approach the prescribed
  gradient over successive corrections. Gridfoam uses the current wall
  temperature as the reference, falling back to the adjacent cell when
  face values are unavailable. This keeps an initially uniform temperature
  unchanged at an insulated wall. Intermediate temperatures can differ
  from OpenFOAM v2412, which uses a 293.15 K reference in these modes.

Each boundary correction advances the history of the returned field,
including corrections before and after a temperature solve. Reusing the
same input field repeats the same correction. A fresh case, replacement
of the patch conditions or a grid transfer starts a new history.
