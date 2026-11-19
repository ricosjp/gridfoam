.. _contributor-adding-boundary-condition:

Adding a boundary condition
===========================

A boundary condition provides the values and coefficients that an operator
needs at a mesh patch. All conditions share a value-fraction representation;
their required runtime inputs determine how they are evaluated.

Choose the interface
--------------------

Use ``LocalBoundaryCondition`` when the condition needs only its field and
patch geometry. Implement ``evaluate(field, patch)`` with a ``PatchFaces``
argument. ``DirichletBC`` and ``NeumannBC`` are small examples.

A condition that reads other fields, fluxes or model constants subclasses
``CoupledBoundaryCondition`` and implements
``evaluate_with(field, patch, inputs)``. ``inputs`` is a ``BoundaryInputs``
holding everything the caller can supply; take each entry through
``require_input(self, inputs.phi, "phi")`` so a missing one fails as
``"<type> requires phi"``. ``InletOutletBC`` reads the flux, for example.
If the condition reads an input no existing caller provides, add an
attribute to ``BoundaryInputs`` and pass it where that field is corrected.

Callers never dispatch on condition types: every stage corrects its field
with ``correct_coupled_boundary(field, BoundaryInputs(...))``, so a new
condition works wherever its inputs are supplied. A caller that cannot
supply an input yet, such as potential-flow initialisation, maps the
condition type to a local stand-in with ``substitutes``.

Each condition declares its ``BoundaryConditionType``. Check the
``fixes_value`` and ``assignable`` flags when the condition prescribes values,
and set ``marks_wall`` when its patch is a wall for the wall distance.

Return boundary coefficients
----------------------------

Evaluation returns ``(fraction, ref_value, ref_gradient)``. Reference values
and gradients have shape ``(F_patch, *component_shape)``. The fraction must
broadcast to that shape. One selects the prescribed value; zero selects the
adjacent cell value plus the distance times the normal gradient. Intermediate
fractions blend the two contributions.

Use ``boundary/conditions/helpers.py`` for shared shape and geometry handling.
Allocate tensors with the field's dtype and device, and respect the patch's
boundary kind and side. ``correct_boundary`` combines evaluations into the
field's stored boundary state.

Convection uses the condition for both flow directions. Put inlet/outlet
switching in the condition itself. Near immersed boundaries, fully fixed
values can also constrain cells; see :ref:`architecture-data-contracts`.

Make the condition selectable
-----------------------------

#. Add its value to ``BoundaryConditionType`` in ``meta/enums.py``.
#. Add parameters and a configuration variant in ``meta/config/condition.py``.
#. Implement it in the appropriate module under ``boundary/conditions/``.
#. Add construction in ``boundary/conditions/factory.py``.
#. For a coupled condition, add any new input to ``BoundaryInputs`` and
   supply it where the field is corrected.
#. Export the class if it is part of the public boundary interface.

Check output shapes, dtype, device, domain patches, and both immersed sides.
Test invalid inputs and the relevant limiting cases. Add an operator-level
test when the new condition changes matrix or flux assembly.
