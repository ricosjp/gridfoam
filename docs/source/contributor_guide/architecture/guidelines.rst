.. _architecture-guidelines:

Working guidelines
==================

Keep each change in the layer that owns its behavior. A new numerical
approximation belongs in ``fv``; a constitutive relation belongs in
``physics``; a different order of pressure and velocity updates belongs in
``algorithm``. Use :doc:`packages` to find the relevant module.

Keep dependencies clear
-----------------------

Configuration models describe accepted inputs and should remain independent
of numerical implementations. Core fields and grids describe data, while
operators, equations, and models perform calculations on that data.

Lower numerical layers must not import ``algorithm`` or ``runner``.
Likewise, ``physics`` must not depend on the coupling algorithm that calls it.
Pass the fields and interfaces a calculation needs instead of reaching up
into the runner for state.

Use ``algorithm/coupling`` for shared stages and ``algorithm/support`` for
pressure and flux helpers. Resolve user-selected implementations at a factory
or configuration boundary. An internal helper does not need an enum or a
factory unless users must select it.

Use existing public exports where available. Otherwise import from the owning
module. Avoid adding eager imports that introduce cycles or load unrelated
physical domains. Preserve import-order checks when changing package exports.

Compose objects behind interfaces
---------------------------------

Roles are interfaces: ``I``-prefixed abstract base classes whose methods are
all abstract. They carry no default implementation, so a forgotten method
fails when the class is instantiated instead of silently doing nothing; an
implementation that has nothing to do returns an empty value explicitly.
A base may also declare constant class attributes, as ``BoundaryCondition``
does with ``fixes_value``.

Concrete classes implement interfaces and are not subclassed. Mark an
implementation of an extension point with ``typing.final``. Share behavior by
holding a collaborator object passed to the constructor, and inject the part
that varies as a small interface (a strategy) instead of overriding a method.
Only registries and factories choose concrete classes; everything else
depends on interfaces. Immutable state such as ``CouplingState``,
``SolverContext`` and ``BoundaryInputs`` stays a value object passed between
those objects.

``tests/unit/test_architecture.py`` checks that no class inherits from a base
with concrete methods. Pydantic models, enums and exceptions are exempt
because their frameworks rely on inheritance.

Preserve field and mesh contracts
---------------------------------

Allocate tensors with ``grid.dtype`` and ``grid.device``. Keep the entity axis
first: a cell field has shape ``(grid.num_cells, *component_shape)``. Use the
field and grid interfaces to distinguish internal, domain, and immersed faces.
See :doc:`data_contracts` for the full layout.

Field updates return new field objects. Use methods such as ``with_data``,
``store_old_time``, and ``store_prev_iter`` so that boundary state and history
follow the intended lifecycle. Keep derived geometry with its grid and rebuild
it when the mesh changes; a module-level cache can mix data from different
simulations.

Connect configuration to behavior
---------------------------------

A configurable feature usually needs changes in four places:

#. Its accepted value and parameters in ``meta/enums.py`` and ``meta/config/``.
#. The factory or scheme parser that selects it.
#. The numerical implementation.
#. Tests showing that the configuration reaches and changes that implementation.

Parsing a new option is only the first step. Check the resulting numerical
behavior as well. For example, a time scheme must use compatible weights in
both the time derivative and the flux correction. The pages under
:doc:`../extending/index` describe common extension points.

Preserve differentiability
--------------------------

Keep differentiable quantities as PyTorch tensors with their computation
graph intact. Convert to NumPy only at an external-library or serialization
boundary that explicitly supports that conversion.

Linear solvers default to an implicit adjoint: the primal iteration runs
without gradient tracking, and ``linalg.adjoint.attach_adjoint`` supplies the
backward path. Supported Krylov solvers can instead receive
``grad_mode="unrolled"`` on the solve call. This is a Python argument, not a
case-file setting.

When a change affects a differentiable calculation, check the primal result
and its gradient on a small deterministic problem.
