.. _user-running-cases:

Running cases
=============

Pick a case from :doc:`../examples/index`. Run commands from the repository
root so paths to meshes and output directories resolve correctly. For a
first run, follow the :doc:`quickstart`.

Choose a device
---------------

The PyTorch extra selects the installed libraries. The case selects the
device used for the calculation. Match the two before running a case.

.. list-table::
   :header-rows: 1

   * - Hardware
     - Extra for ``uv sync --extra … --group dev``
     - ``simulator.device``
   * - CPU
     - ``cpu``
     - ``cpu``
   * - NVIDIA GPU
     - ``cu118`` or ``cu124``
     - ``cuda``

Install one extra at a time. See :doc:`../contributor_guide/development_setup`
for installation commands. The bundled flow and heat cases select CUDA.
The small case in :doc:`usage` runs on CPU as supplied.

Choose how to start
-------------------

**Run the settings in a YAML file.** Use the command-line runner for a
configured simulation. For example, after selecting the device in the
channel case, run

.. code-block:: console

   $ uv run python -m gridfoam.runner examples/hagen_poiseuille/gridfoam/case.yaml

**Run an example with extra logic.** Use the Python command listed in
:doc:`../examples/index` when a script moves a boundary, supplies a custom
equation, computes a loss or updates a parameter. The YAML provides the
settings. The script supplies those extra steps.

**Write a Python program.** See :doc:`usage` to inspect intermediate
fields, change the initial state or evaluate gradients.

Find and keep results
---------------------

Before starting a second run, check ``simulator.control.output.output_dir``
and ``overwrite_file``. Set a new directory to compare runs. With
``overwrite_file: false``, the runner rejects a conflicting output series.

The default writer saves field snapshots at the configured intervals and
converts them to VTK when the loop finishes. Open the ``.pvd`` collection
in ParaView to browse steps. For the channel example, look under
``examples/hagen_poiseuille/gridfoam/outputs``. Individual analysis scripts
may produce their own plots or print a comparison instead.

See :doc:`configuration` to change the case settings.
