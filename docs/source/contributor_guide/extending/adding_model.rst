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

For a turbulence closure, see ``physics/turbulence/closure.py`` and the model
metadata in ``physics/turbulence/models.py``. The metadata describes required
fields and transport terms; update it when the model introduces either.

Transported turbulence models
-----------------------------

Implement ``ITurbulenceModel`` under ``physics/turbulence/transport/``.
``momentum_viscosity`` supplies the state used by the momentum equation;
``correct`` returns the updated turbulence state after pressure correction.
The caller passes the evolving velocity, flux, and time-step information.

Register the configuration in ``meta/config/property.py`` and construction
in ``physics/turbulence/transport/factory.py``. Use ``TurbulenceState`` to carry
model fields and solve records. The k–epsilon and Spalart–Allmaras
implementations provide examples of transported models; ``AlgebraicTransport``
provides the algebraic path.

Heat and other domains
----------------------

Temperature, buoyancy, and radiation are implemented under ``physics/heat/``.
A new physical domain can be a sibling package that uses ``fv`` and
``equation``. Pass coupling inputs explicitly and keep the model independent
of ``algorithm`` and ``runner``.

Validate the model
------------------

Check configuration parsing, model selection, and a known numerical limit.
For example, zero turbulent viscosity should recover the molecular value.
Use the grid's dtype and device, preserve field shapes, and document which
state the model returns. Include a coupled case when the model changes the
flow workflow, and a gradient check for parameters intended for optimization.
