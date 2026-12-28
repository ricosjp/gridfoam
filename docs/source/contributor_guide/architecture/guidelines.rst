.. _architecture-guidelines:

Working guidelines
==================

Use :doc:`packages` to choose where a change belongs. Put numerical
approximations in ``fv``, constitutive relations in ``physics`` and the
order of pressure and velocity updates in ``algorithm``. See
:doc:`interfaces` for how to share code and data between implementations
and :ref:`mechanical-checks` for the checks run in CI.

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

The :ref:`package diagram <package-layers>` follows the ``gridfoam layers``
contract in ``pyproject.toml``. Imports under ``if TYPE_CHECKING:`` count.
The documented exception lets core fields annotate boundary conditions.
Record any such exception in ``ignore_imports`` with its reason.

A second contract checks dependencies within ``runner``. ``simulation``
and ``flow_problem`` share the numerical step through ``_advance``. They
stay independent of each other. Run ``make lint`` to check both contracts.

Import from the owning module
-----------------------------

Inside ``gridfoam``, import a name from its defining module. Use package
exports for the two shared vocabularies, ``gridfoam.core.fields`` and
``gridfoam.meta.config``.

A package ``__init__`` can expose a curated API through ``__all__`` for
scripts and users, as ``gridfoam.boundary`` and ``gridfoam.runner`` do.
Leave it empty when importing it would load an entire physical domain,
as in ``gridfoam.physics``. Imports from your own package's ``__init__``
can create cycles.

Keep modules whose names start with ``_`` private to the package. When an
interface exposes a type to other packages, move it into a public module.
For example, ``IGrid`` returns ``PatchFaces`` from ``core/grid/patch_faces.py``.

Preserve field and mesh contracts
---------------------------------

Allocate tensors with ``grid.dtype`` and ``grid.device``. Keep the entity axis
first. A cell field has shape ``(grid.num_cells, *component_shape)``. Use the
field and grid interfaces to distinguish internal, domain, and immersed faces.
See :doc:`data_contracts` for the full layout.

Field updates return new field objects. Use methods such as ``with_data``,
``store_old_time``, and ``store_prev_iter`` so that boundary state and history
follow the intended lifecycle. Keep derived geometry with its grid and rebuild
it when the mesh changes. A module-level cache can mix data from different
simulations.

Connect configuration to behavior
---------------------------------

Check the path of a new setting from its definition to its numerical effect.

#. Its accepted value and parameters in ``meta/enums.py`` and ``meta/config/``.
#. The factory or scheme parser that selects it.
#. The numerical implementation.
#. Tests showing that the configuration reaches and changes that implementation.

Parsing a new option is only the first step. Check the resulting numerical
behavior as well. For example, a time scheme must use compatible weights in
both the time derivative and the flux correction. The pages under
:doc:`../extending/index` describe common extension points.

Validate input where it is decided
----------------------------------

Choose the earliest check that has enough information to decide the value.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - The check needs
     - Put it in
   * - ranges, finiteness or combinations of settings in the case file
     - the configuration schema, as ``Field(gt=0, allow_inf_nan=False)``
       or a ``model_validator``
   * - the grid, fields or other runtime objects
     - the runner, for example ``validate_case``
   * - the arguments of a class that Python code can build directly
     - that class's ``__init__``, even if the schema also checks them

``read_config`` validates a ``GridfoamConfig`` object again, because
``model_copy(update=...)`` skips validation. A runner therefore does not
repeat schema checks.

Do not branch on a value the schema or the type already rules out. Remove
an enum member the code does not support instead of rejecting it later. End
a ``match`` over every member of an enum with ``case _: assert_never(x)``,
so pyrefly reports a member added without a branch. Keep a ``raise`` only
when the default branch is reachable, for example when the matched type
comes from another library or the configuration allows more members than
the ``match`` handles.

Preserve differentiability
--------------------------

Keep differentiable quantities as PyTorch tensors with their computation
graph intact. Convert to NumPy only at an external-library or serialization
boundary that explicitly supports that conversion.

Linear solvers default to an implicit adjoint. The primal iteration
runs without gradient tracking. ``linalg.adjoint.attach_adjoint`` supplies
the backward path after each differentiated component converges.
For truncated Krylov iterations, pass ``SolverGradMode.UNROLLED`` through
``SolvePass.grad_mode`` or the solver's ``grad_mode`` argument. See
:doc:`../../user_guide/differentiation` for convergence requirements.

When changing a differentiable calculation, check the primal result and
its gradient on a small deterministic problem.
