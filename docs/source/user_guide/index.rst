.. _user-guide:

User guide
==========

Start by running a small simulation, then adapt its configuration to your
problem. All commands in this guide assume you are in the repository root.

#. :doc:`quickstart` — install gridfoam and run a cavity on CPU.
#. :doc:`usage` — run a case from Python, control individual steps or compute gradients.
#. :doc:`running_cases` — choose a device, run a case and locate its output.
#. :doc:`configuration` — change the mesh, numerical methods, and output settings.
#. :doc:`differentiation` — choose a derivative and vary a boundary value.
#. :doc:`numerical_validation` — understand what the numerical checks establish.
#. :doc:`troubleshooting` — diagnose failed runs, missing output and gradient errors.

.. toctree::
   :maxdepth: 1
   :hidden:

   quickstart
   usage
   running_cases
   configuration
   differentiation
   numerical_validation
   troubleshooting
