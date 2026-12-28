Optimization and sensitivity
============================

Use optimization to recover a parameter from a synthetic observation.
Use a sensitivity calculation to measure the local effect of changing
one equation term.

Recover a parameter
-------------------

.. code-block:: console

   $ uv run python -m examples.optimize.lid_velocity.run

.. figure:: /_static/examples/lid_velocity.png
   :alt: Estimated lid speed approaching one as the squared probe error falls
   :width: 100%

   Starting at 0.25, the estimated lid speed reached 0.9989 after
   28 updates. The last loss is evaluated before the final update.

Try a different initial guess and inspect ``plots/history.png``.
Each script constructs its own observation and checks that the estimated
parameter is within 0.5% of its known value. These noise-free tests use
the same model to generate and fit the data.

Replace ``lid_velocity`` in the command with any name below.

* ``wall_temperature`` recovers the hot-wall temperature from a slab probe.
* ``lid_velocity`` recovers cavity lid speed from a near-lid velocity probe.
* ``inlet_velocity`` recovers inlet speed from a downstream probe.
* ``viscosity`` recovers kinematic viscosity from a channel centerline probe.
* ``inlet_pressure`` recovers inlet pressure from channel speed.
* ``prandtl`` recovers the Prandtl number from a temperature probe.

For fixed-grid flow, start with :doc:`../user_guide/differentiation`.
``examples/optimize/simple_from_yaml.py`` estimates viscosity from a YAML
case. To differentiate a converged SIMPLE solution, run the small cavity
example below. It prints the derivatives of the mean x velocity in the
upper half of the cavity with respect to log viscosity and lid speed,
followed by the forward and adjoint iteration counts.

.. code-block:: console

   $ uv run python -m examples.optimize.simple_fixed_point

For heat transfer and equation-term sensitivities, the examples also
provide ``examples/_differentiable.py``. This helper accepts boundary
values, viscosity, Prandtl number and equation-term weights as tensors.
It unrolls SIMPLE and uses an implicit adjoint for each linear solve.
The examples set ``relTol: 0`` so the solvers reach their absolute
tolerance. See :doc:`../verifications/gradients/gradients`.

Sensitivity to equation terms
-----------------------------

The scripts under ``examples/sensitivity/`` scale assembled terms and compare
autograd with central finite differences at unit weights:

.. code-block:: console

   $ uv run python -m examples.sensitivity.outlet_velocity.run
   $ uv run python -m examples.sensitivity.temperature.run

``outlet_velocity`` measures the outlet mean velocity of a pressure-driven
channel. ``temperature`` measures a mean temperature in forced convection.
Their ``operators`` mappings identify the momentum or energy terms being
perturbed.

Read the sign first. A negative derivative means that increasing the
term’s weight locally reduces the reported quantity. Compare magnitudes
within one objective, then check the relative difference from a central
finite difference. The script fails if this difference exceeds 1e-5.
See :doc:`../verifications/gradients/adjoint_gradient` for a step-size
study and :doc:`../verifications/gradients/forces` for drag and lift.
