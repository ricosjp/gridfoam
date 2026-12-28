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

These rules are checked by the ``gridfoam layers`` contract of
import-linter in ``pyproject.toml``. From top to bottom the layers are::

   runner
   adjoint | post
   algorithm
   physics
   equation
   linalg
   fv | boundary | io
   core
   meta
   utils

A package may import the layers below it, never those above. Packages on
one line, separated by ``|``, must not import each other. ``make lint``
runs ``lint-imports``. Imports inside ``if TYPE_CHECKING:`` count too: a
type-only dependency is still a dependency, so an exception needs an
explicit ``ignore_imports`` entry with a comment that explains it.

Import from the owning module
-----------------------------

Inside ``gridfoam``, import a name from the module that defines it, not from
a package ``__init__``. Two vocabulary packages are the exception:
``gridfoam.core.fields`` and ``gridfoam.meta.config`` are imported through
their package exports, because almost every module uses them.

A package ``__init__`` does one of two things:

* It re-exports a curated public API and lists it in ``__all__``, as
  ``gridfoam.boundary`` and ``gridfoam.runner`` do. Scripts and users import
  from there.
* It re-exports nothing, as ``gridfoam.physics`` does, when importing it
  would load an entire physical domain.

Never import from your own package's ``__init__``; that creates import
cycles. Avoid eager imports that load unrelated physical domains.

A module whose name starts with ``_`` is private to its package. Import it
only from modules in the same package. If one of its names becomes part of
another package's API, for example as a type in an interface signature,
the module is public: remove the underscore instead of importing it from
outside. ``core/grid/patch_faces.py`` became public this way, because
``IGrid`` returns ``PatchFaces``.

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

A stage returns what it produced, its fields and its solve records, in a
result object such as ``StageResult``; it does not append to a list that
the caller passes in. One caller, such as ``CouplingIteration.run``,
collects the records in order. A tuple of ``SolveRecord`` is called
``records`` (type ``SolveRecords``); ``performances`` names
``SolverPerformance`` values.

Arguments that always travel together are one value object. ``SolvePass``
carries the ``Final`` selection and the gradient mode through every stage,
model and equation solve; ``SolverContext`` carries the discretization,
solvers and term weights, so a function takes ``context`` instead of
``scheme``, ``solution`` and ``operators``. A stage function that reads
several fields of ``CouplingState`` takes the state, not each field.
Replace a value with ``as_final()`` or ``dataclasses.replace`` instead of
adding a keyword next to it.

Accept convenience types only at a public boundary and narrow them there.
``fvm.laplacian``, ``laplacian`` and ``solve_poisson`` accept a numeric
diffusivity and promote it with ``uniform_diffusivity`` after choosing the
``laplacian(<psi>)`` scheme key; the assembly and every internal viscosity,
such as ``CouplingState.nu_eff``, are ``CellField`` only, so no
``isinstance`` branch for a number remains inside.

Iteration state is replaced, not mutated. A linear solver keeps its
tolerances in a frozen ``ResidualMonitor`` and builds a new frozen
``ScalarPerformance`` on each iteration with ``update``; ``stops`` decides
when the loop ends. Time history follows the same rule: the archive returns
a new ``TimeHistory`` once per step and stores it in
``CouplingState.history``; no operator updates state as a side effect of
being called, so calling it twice gives the same matrix. The runner keeps
the rule for a whole run: ``Simulation.step`` passes a frozen ``SimulationState``
through the user equations and the flow algorithm, each stage returning a
new one, and stores the last one on the case once. Initialization and
remesh return a new case the same way. ``Simulation.state`` is the only
value that changes between steps; ``fields`` and ``fluxes`` are read-only
views of it. To change a field from a script, replace the state, for
example ``case.state = case.state.with_fields({...}).with_initial_flow(p)``.

Group values by how often they change. ``SolverContext`` is fixed for a
case, ``TimeLevel`` (``dt``, ``r_delta_t`` and the histories) changes per
step, and ``SolvePass`` changes per pass. A solve takes the three values,
not their fields one by one.

When two classes run the same sequence, keep one class for the sequence
and inject what differs. ``WeightedEquation`` weights, relaxes and solves
any ``IEquation``, so an equation only corrects and assembles.
``TwoEquationTransport`` runs the k-epsilon and SST order once with an
``ISecondEquation`` for the second field.

Branch on such a class attribute, not on the concrete class: write
``condition.evaluated`` instead of ``isinstance(condition, EmptyBC)``, so a
new class declares its behavior in one place. A user switch that turns a
stage on or off selects one of two implementations at the factory, as
``momentumPredictor`` selects ``MomentumPredictor`` or
``MomentumAssembler``; it does not travel into the stage as a ``bool``.
Mutually exclusive variants are one enum, such as ``Consistency``, not
several booleans that allow meaningless combinations.

``tests/unit/test_architecture.py`` checks that no class inherits from a base
with concrete methods. Pydantic models, enums and exceptions are exempt
because their frameworks rely on inheritance. A configuration model still
holds another model instead of inheriting two concrete ones:
``ArrheniusTransportConfig`` holds its base law and its Arrhenius
coefficients.

Place interfaces and the data they exchange
-------------------------------------------

Every ``I``-prefixed interface of a package lives in that package's
``interfaces.py``; a reader should find all extension points of a package
in one file. Implementations live in their own modules.

Place the value objects an interface uses by who shares them:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - The value object is
     - Put it in
   * - an input or output of one interface only, such as ``BoundaryInputs``
       or ``NutInputs``
     - that interface's ``interfaces.py``, next to the interface
   * - state passed between interfaces or held across steps, such as
       ``CouplingState`` or ``TensorState``
     - the package's ``state.py``
   * - a result one interface returns and another consumes, such as
       ``Prediction`` and ``FlowStep``
     - the package's ``result.py``
   * - shared by many packages, such as ``CellField`` or ``FvMatrix``
     - the owning module of its layer (``core/fields``, ``fv/matrix``)

When an interface needs only part of a larger concrete object, pass that
part as a value instead of the object. ``IPhysicsModule.initialize`` takes a
``SimulationState`` and a ``ModuleSetup`` (grid, schemes and solvers) and returns a
new ``SimulationState``, so physics modules neither depend on ``Simulation`` nor
change it.

Place enumerations by who selects and uses them:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - The enumeration is
     - Put it in
   * - selected in a case file, or used by more than one layer, such as
       ``TransportModelType``, ``FaceSide`` or ``SolverGradMode``
     - ``meta/enums.py``
   * - used inside one package only, such as ``TurbulencePolicy``
     - that package; its ``interfaces.py`` when an interface takes it

A configuration choice is a ``StrEnum`` member, not a string literal. Write
``operation: RegionOperation`` or ``type: Literal[RegionType.BOX]`` instead
of ``Literal["mean", "max"]``, so the accepted values have one definition
that the schema and the implementation share.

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

Validate input where it is decided
----------------------------------

Check each value once, at the point where it can first be decided:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - The check needs
     - Put it in
   * - only the case file: ranges, finiteness, combinations of settings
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

Linear solvers default to an implicit adjoint: the primal iteration runs
without gradient tracking, and ``linalg.adjoint.attach_adjoint`` supplies the
backward path once each differentiated component converges to its absolute
``tolerance`` (set ``relTol: 0``) with finite values. Supported Krylov solvers
can instead receive ``grad_mode="unrolled"`` on the solve call, or
``SolvePass.grad_mode`` above ``linalg``, to differentiate a truncated
iteration; the initial guess and preconditioner factors stay detached in both
modes. This is a Python argument, not a case-file setting.

When a change affects a differentiable calculation, check the primal result
and its gradient on a small deterministic problem.

What the checks enforce
-----------------------

Some of these guidelines are checked mechanically; the rest rely on review.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Check
     - Rule
   * - ``lint-imports`` (``make lint``)
     - Layer order and independence of sibling packages.
   * - ruff ``INP001`` (``make lint``)
     - Every directory under ``src`` has an ``__init__.py``. import-linter
       does not analyze namespace subpackages, so a missing file would hide
       their imports from the layer check.
   * - pyrefly (``make lint``)
     - Types in ``src``, ``tests``, ``examples``, ``experiments``,
       ``validations`` and ``verifications``, including exhaustive
       ``match`` statements that end in ``assert_never``.
   * - Runtime type checks (``make cpu-test``)
     - Argument types and array shapes of every annotated call in the
       test suite. See :doc:`../development_setup`.
   * - ``tests/unit/test_architecture.py``
     - Classes inherit only interfaces. Modules import names from their
       owning module, not from a package ``__init__``.
   * - ``tests/unit/test_case_configs.py``
     - Every YAML case file outside ``src`` validates against the current
       configuration schema.
   * - ``tests/unit/test_code_tours.py``
     - Every CodeTour step points at an existing file, and its ``pattern``
       matches exactly once.

Review checks the rest: private modules, the placement of interfaces,
their data and enumerations, where input is validated, and composition
over inheritance outside ``src``.
