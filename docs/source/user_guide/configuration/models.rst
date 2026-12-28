.. _user-models:

Physical models
===============

``simulator.application`` defaults to ``incompressibleFlow``. An
``equations`` application instead runs the scalar equations listed under
``simulator.equations`` and has no pressure–velocity algorithm.

Laminar flow
------------

Start with the cavity settings under ``simulator``. The Newtonian law
uses a uniform kinematic viscosity ``nu``. The laminar ``Stokes`` setting
selects the viscous stress model.

.. literalinclude:: ../../../../examples/cavity/gridfoam/case.yaml
   :language: yaml
   :start-at: properties:
   :end-before: device:
   :dedent: 2

Turbulence
----------

Match the model with the fields, wall conditions, schemes and linear
solvers it needs. For example, ``examples/ahmed_body_rans/gridfoam/case.yaml``
sets ``simulationType: RAS`` and ``model: kOmegaSST`` in
``properties.turbulence``. It defines ``k``, ``omega`` and ``nut`` in
addition to velocity and pressure. Copy these settings together when
starting a similar case. Check the near-wall resolution against the
:doc:`turbulent flow benchmarks <../../validations/index>` and review
the :ref:`wall-function defaults <wall-model-choices>`.

Heat transfer
-------------

For buoyancy-driven flow, the heated cavity adds a scalar temperature
field ``T`` and a ``boussinesq`` block under ``properties``. Use its
temperature boundary conditions, energy schemes and solver as a starting
point. The Prandtl number ``Pr`` relates the kinematic viscosity to
thermal diffusivity. The gravity vector ``g`` sets the direction of gravity.

.. literalinclude:: ../../../../examples/heated_cavity/gridfoam/case.yaml
   :language: yaml
   :start-at: boussinesq:
   :end-before: device:
   :dedent: 4

See :ref:`user-heat-boundaries` for wall inputs and relaxation.
Active radiation requires Boussinesq heat transport. The
:doc:`physical model reference <../../api_reference/models>` describes
the implementations. See :doc:`../../examples/index` for runnable cases.
