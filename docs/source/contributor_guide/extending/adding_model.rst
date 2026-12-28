.. _contributor-adding-model:

Adding a physical model
=======================

Physical models live under ``gridfoam.physics`` and use the numerical layers
to assemble constitutive terms or solve transport equations. Choose the domain
that owns the new model: flow, turbulence, or heat.

Viscosity and constitutive relations
------------------------------------

Laminar viscosity is evaluated in ``physics/flow/viscosity.py``.
``viscosity_from_fields`` selects the temperature field and requests the
configured velocity gradient only for laws that need the strain rate.
``kinematic_viscosity`` evaluates the law with those inputs. Add the model's
parameters to ``meta/config/property.py`` and its serialized choice to the
appropriate enum. Keep the calculation in PyTorch so parameters can remain
differentiable.

Turbulence closures
-------------------

A turbulence closure is assembled from objects, not subclasses. Its module
provides:

an ``IEddyViscosity``
   The ``nut`` formula, with its coefficients bound from the
   configuration. It reads its inputs through ``NutInputs``, which checks
   the presence and dimension of each transported field.
an ``ITurbulenceModel``
   The model the algorithm calls. Algebraic closures reuse
   ``AlgebraicTurbulence``. A transported model holds an
   ``EddyViscosityUpdater`` (the ``nut`` refresh, its wall functions and the
   momentum viscosity) and solves each field as a
   ``TurbulenceTransportEquation``, an ``IEquation`` whose model-specific
   sources are an ``ISourceTerms`` strategy. Like every equation it is
   solved by ``WeightedEquation``, which takes the field's ``floor`` (as
   OpenFOAM ``bound``) and its pinned wall cells as ``fixed``. A
   two-equation RAS closure reuses ``TwoEquationTransport``, which runs the bound, wall, production,
   second-field and ``k`` sequence once, and supplies only an
   ``ISecondEquation``: the second field, both diffusivities and both
   source sets.
a ``TurbulenceClosure``
   The factory value that wires the two together, with the
   ``TurbulenceModelInfo``: the transported field names and their
   dimensions, whether the closure reads the wall distance or ``grad(U)``,
   and the term names its equations assemble. Build the term names from
   each source strategy's ``TERM_NAMES`` with ``transport_term_names`` so
   they cannot drift from what ``assemble`` returns.

Transported fields live in ``TurbulenceState.transported`` under their
OpenFOAM names, so a new model needs no change to the state. Register the
configuration in ``meta/config/property.py`` and list the closure in
``TURBULENCE_MODELS`` in ``physics/turbulence/registry.py``.
``K_EPSILON`` and ``SPALART_ALLMARAS`` are transported examples;
``SMAGORINSKY`` is an algebraic one.

Heat and other domains
----------------------

Temperature, buoyancy, and radiation are implemented under ``physics/heat/``.
A new physical domain can be a sibling package that uses ``fv`` and
``equation``. Pass coupling inputs explicitly and keep the model independent
of ``algorithm`` and ``runner``.

Connect the model to the runner
-------------------------------

The runner knows no model by name. Each model it composes implements
``IPhysicsModule`` from ``runner/physics_modules/interfaces.py``. Every method
is abstract, so a module states each demand explicitly and returns an empty value when it has
none:

``fields``
   A ``FieldRequirement`` per field it reads or solves. The requirement
   carries the dimension to check, the component shape when the case must
   define the field, and four flags: ``solved`` (``fvSolution`` must name a
   solver), ``transient`` (a time derivative, so ``localEuler`` needs
   ``rDeltaT``), ``memory`` (a Crank–Nicolson history) and ``reported``
   (``solverInfo`` reports the residual by default). Histories and reports
   follow the insertion order of this mapping. The time archive advances
   each history once per step, after the unknown's old level is stored.
``initialize``
   Field preparation once velocity, pressure, ``phi`` and ``nu`` exist. It
   receives the ``SimulationState`` and a ``ModuleSetup`` and returns a new
   ``SimulationState``; a module with nothing to prepare returns the state it
   received.
``contributions``
   One ``ModuleContributions``: ``ICoupledStage`` instances solved before
   the pressure equation, and ``IBodyForce`` instances its fields exert on
   momentum. The forces of all modules add up. Return an empty value when
   the module adds neither. ``HeatModule`` returns ``BoussinesqBuoyancy``
   together with its ``BoussinesqEnergy`` stage, so the heat settings reach
   the flow algorithm from that module only.

A new turbulence closure needs no module of its own: ``TurbulenceModule``
reads everything from its ``info``. A new physical domain adds one file to
``runner/physics_modules/`` and one line to ``select_modules`` in
``selection.py``, which decides from the configuration which modules a case
uses. A module outside the package is passed as
``Runner.prepare(modules=(module,))`` instead: it runs after the selected
ones, its ``fields`` are checked against the case and fields marked
``memory`` receive histories. ``examples/extending/physics_module``
adds a mean-age-of-air equation this way.

Validate the model
------------------

Check configuration parsing, model selection, and a known numerical limit.
For example, zero turbulent viscosity should recover the molecular value.
Use the grid's dtype and device, preserve field shapes, and document which
state the model returns. Include a coupled case when the model changes the
flow workflow, and a gradient check for parameters intended for optimization.
