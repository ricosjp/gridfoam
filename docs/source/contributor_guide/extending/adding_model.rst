.. _contributor-adding-model:

Adding a physical model
=======================

Physical models live under ``gridfoam.physics`` and use the numerical layers
to assemble constitutive terms or solve transport equations. Choose the domain
that owns the new model: flow, turbulence, or heat.

Viscosity and constitutive relations
------------------------------------

Laminar viscosity is evaluated in ``physics/flow/viscosity.py``. Add the
model's parameters to ``meta/config/property.py`` and its serialized choice
to the appropriate enum. Keep the calculation in PyTorch so parameters can
remain differentiable.

Turbulence closures
-------------------

A turbulence closure is one ``TurbulenceTransport`` subclass
(``physics/turbulence/transport/base.py``) that declares three things in its
own module:

``info``
   A ``TurbulenceModelInfo``: the transported field names and their
   dimensions, whether the closure reads the wall distance or ``grad(U)``,
   and the term names its equations assemble. The runner validates the
   case and allocates time histories from this declaration alone.
``eddy_viscosity``
   The ``nut`` formula. It reads its inputs through ``NutInputs``, which
   checks the presence and dimension of each transported field.
``correct``
   The transport equations, for a transported model. An algebraic closure
   subclasses ``AlgebraicTransport`` and only refreshes ``nut``.

The base class supplies the momentum viscosity, the ``nut`` refresh with its
wall functions, and ``ddt`` with the equation's Crank–Nicolson history.
Transported fields live in ``TurbulenceState.transported`` under their
OpenFOAM names, so a new model needs no change to the state.

Register the configuration in ``meta/config/property.py`` and add one line
to ``TURBULENCE_MODELS`` in ``physics/turbulence/transport/registry.py``.
``KEpsilonTransport`` and ``SpalartAllmarasTransport`` are transported
examples; ``SmagorinskyTransport`` is an algebraic one.

Heat and other domains
----------------------

Temperature, buoyancy, and radiation are implemented under ``physics/heat/``.
A new physical domain can be a sibling package that uses ``fv`` and
``equation``. Pass coupling inputs explicitly and keep the model independent
of ``algorithm`` and ``runner``.

Connect the model to the runner
-------------------------------

The runner knows no model by name. Each model it composes is a
``PhysicsModule`` in ``runner/modules.py`` that declares, with empty
defaults:

``fields``
   A ``FieldRequirement`` per field it reads or solves: the dimension to
   check, the component shape when the case must define the field, whether
   ``fvSolution`` must name a solver, and whether the field has a time
   derivative (``localEuler`` then needs ``rDeltaT``).
``memory_equations``
   Equations that keep a Crank–Nicolson history.
``reported_fields``
   Fields whose residuals ``solverInfo`` reports by default.
``initialise``
   Field preparation once velocity, pressure, ``phi`` and ``nu`` exist.
``coupled_stages``
   ``ICoupledStage`` instances solved before the pressure equation.

A new turbulence closure needs no module of its own: ``TurbulenceModule``
reads everything from its ``info``. A new physical domain adds a module
and one line to ``select_modules``, which decides from the configuration
which modules a case uses.

Validate the model
------------------

Check configuration parsing, model selection, and a known numerical limit.
For example, zero turbulent viscosity should recover the molecular value.
Use the grid's dtype and device, preserve field shapes, and document which
state the model returns. Include a coupled case when the model changes the
flow workflow, and a gradient check for parameters intended for optimization.
