.. _user-quickstart:

Quickstart
==========

This guide runs a lid-driven cavity: fluid in a box moves because the top
wall slides. The example uses PISO to advance velocity and pressure in time.
Run the commands below from the repository root.

Install gridfoam
----------------

You need Python 3.12 and `uv <https://docs.astral.sh/uv/>`_. Install the CPU
dependencies and development tools with:

.. code-block:: console

   $ uv sync --extra cpu --group dev

Fluxel and graphlow are installed as project dependencies. For a CUDA
environment, see :doc:`../contributor_guide/development_setup`.

Select CPU in the case
----------------------

Open ``examples/cavity/gridfoam/case.yaml`` and change ``device: cuda`` to
``device: cpu`` inside the ``simulator`` block. The bundled case selects CUDA,
so this change is required for the CPU installation above.

The other settings already define the mesh, moving wall, initial fields,
time step, and output directory.

Run the simulation
------------------

.. code-block:: console

   $ uv run python -m gridfoam.runner examples/cavity/gridfoam/case.yaml

The runner loads and validates the YAML, builds the mesh, and advances the
simulation to ``endTime``. It saves field snapshots during the run and converts
them to VTK when the run completes.

View the results
----------------

Results are written to ``examples/cavity/gridfoam/outputs``, as specified by
``simulator.control.output.output_dir``. Open the generated VTK files in
ParaView to inspect the velocity ``U`` and pressure ``p``. The example enables
``overwrite_file``, so use a different output directory if you want to keep
results from several runs.

Next steps
----------

* :doc:`configuration` explains the settings used in the case file.
* :doc:`running_cases` lists other examples and their hardware settings.
* :doc:`../api_reference/runner` shows how to run a case from Python.
