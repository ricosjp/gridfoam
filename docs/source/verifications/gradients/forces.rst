Drag and lift gradients
=======================

Differentiate forces on the bottom wall of a channel with respect to
kinematic viscosity. Both derivatives agree with central differences
within the relative tolerance of 1e-5.

Results
-------

.. csv-table::
   :file: /_static/verifications/gradients/forces/derivatives.csv
   :header-rows: 1

.. figure:: /_static/verifications/gradients/forces/derivatives.png
   :width: 100%
   :align: center
   :alt: Relative mismatches in drag and lift derivatives

   The dotted line marks the relative tolerance. Smaller values indicate closer agreement.

Setup
-----

Start from ``examples/optimize/simple_from_yaml.yaml`` and use a 6 × 6
unit channel with unit depth. The inlet speed, force reference speed,
density and reference area are all one. Select the bottom wall to keep
the normal force from cancelling against the opposite wall.

Use ``FlowProblem.solve(mode="adjoint", evaluate_forces=True)`` at
viscosity 0.1. Each force component uses its own adjoint seed.
The central difference uses two fresh solves with perturbations of
±1e-5. Each reference derivative must exceed 1e-6 in magnitude.

Limitations
-----------

The check includes the direct dependence of viscous traction on viscosity.
It covers laminar flow on a fixed mesh. See :doc:`adjoint_gradient` for
a sweep over finite-difference steps.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m verifications.gradients.forces.run
