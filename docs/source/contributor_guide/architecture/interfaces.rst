.. _architecture-interfaces:

Interfaces and shared data
==========================

Use an abstract interface for an operation that has several implementations.
Pass shared inputs and results as values. See :doc:`../extending/index`
for examples of each extension point.

Compose implementations
-----------------------

Declare the methods of an ``I``-prefixed abstract base class as abstract.
A missing method then fails at construction. A stage with no work to do
returns an empty result explicitly. An interface can also declare constants
such as ``BoundaryCondition.fixes_value``.

Mark concrete implementations of extension points with ``typing.final``.
Share behavior through collaborators supplied to the constructor. Registries
and factories select concrete implementations. For example,
``momentumPredictor`` selects ``MomentumPredictor`` or ``MomentumAssembler``
at construction. The stage then calls the selected object.

When two classes follow the same steps, extract the sequence and supply
the varying operation through an interface. ``WeightedEquation`` weights,
relaxes and solves any ``IEquation``. The equation only needs to correct
and assemble. ``TwoEquationTransport`` shares the k-epsilon and SST sequence
through an ``ISecondEquation`` for the second field.

Use behavior declared by the interface, such as ``condition.evaluated``.
Represent mutually exclusive alternatives with one enum, such as
``Consistency``, to rule out impossible combinations.

Pydantic models, enums and exceptions rely on framework inheritance and
are exempt from the check in ``tests/unit/test_architecture.py``. Continue
to compose configuration models. For example, ``ArrheniusTransportConfig``
holds its base law and its Arrhenius coefficients.

Pass data by lifetime
---------------------

Group values that travel together. A stage reading several fields of
``CouplingState`` can take the state as one argument. The same principle
applies to equation inputs.

.. list-table::
   :header-rows: 1

   * - Lifetime
     - Object
     - Contents
   * - Case
     - ``SolverContext``
     - Discretization, solvers and term weights
   * - Step
     - ``TimeLevel``
     - ``dt``, ``r_delta_t`` and histories
   * - Solve pass
     - ``SolvePass``
     - ``Final`` selection and gradient mode

Use ``as_final()`` or ``dataclasses.replace`` to change a value.
Return each stage's fields and solve records together in a result such
as ``StageResult``. One caller, such as ``CouplingIteration.run``, collects
the records in order. Use ``records`` for a ``SolveRecords`` tuple and
``performances`` for ``SolverPerformance`` values.

A linear solver holds tolerances in a frozen ``ResidualMonitor`` and builds
a new ``ScalarPerformance`` with ``update`` each iteration. ``stops`` decides
when to exit. Similarly, the time archive advances ``TimeHistory`` once
per step. Operators read that history, so repeated assembly gives the
same matrix. See :doc:`execution` for how the runner stores the new state.

Accept convenience types at the public boundary. ``fvm.laplacian``,
``laplacian`` and ``solve_poisson`` accept a numeric diffusivity. After
selecting the ``laplacian(<psi>)`` scheme key, they promote it with
``uniform_diffusivity``. The assembly code can then work with ``CellField``
throughout, including for ``CouplingState.nu_eff``.

Place interfaces and the data they exchange
-------------------------------------------

Keep each package's ``I``-prefixed interfaces in its ``interfaces.py`` and
their implementations in separate modules. Choose the location of a
value object according to who uses it.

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

Choose the location of an enum by who selects and uses it.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - The enumeration is
     - Put it in
   * - selected in a case file, or used by more than one layer, such as
       ``TransportModelType``, ``FaceSide`` or ``SolverGradMode``
     - ``meta/enums.py``
   * - used inside one package only, such as ``TurbulencePolicy``
     - that package, in ``interfaces.py`` when an interface takes it

Represent configuration choices with ``StrEnum`` members. For example,
``operation: RegionOperation`` and ``type: Literal[RegionType.BOX]`` let
the schema and implementation share a single definition.
