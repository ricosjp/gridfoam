Benchmark methodology
=====================

Workload
--------

The laminar motorBike case uses ``tests/profile/data/config.yaml``.
Every gridfoam point starts in a fresh pytest process. Both solvers run
one discarded warm-up followed by five measured rounds by default.
Use ``--rounds`` to change the number of measurements. Each round starts
from the original case and runs the specified number of SIMPLE steps.

* **Solve / step** is the median of the solver times divided by the step count.
  The spread is the population standard deviation of the measured solver
  times divided by the same count.
* **Total** is median elapsed time for a whole round. Gridfoam includes
  meshing, initialization and solving. OpenFOAM times the full ``Allrun``,
  including meshing, decomposition when parallel, and VTK output.
* **Memory** uses MiB (1,048,576 bytes). See :doc:`memory` for the scope
  of each counter.

The history compares points with the same solver, device model, CPU model,
operating system, Python and solver software versions, case ID, cell count,
root resolution, steps, threads or MPI ranks, timing scope and sample counts.
The case ID includes the input mesh contents and ignores the output path.
A local change over 20% slower than the last matching median is flagged
for investigation. It does not fail the run. Repeat the measurement on an
idle machine and check the solver iteration count before drawing conclusions.

Run locally
-----------

Install the development dependencies from :doc:`../contributor_guide/development_setup`.
The default sweep uses four root resolutions and can take considerable
time. The following command runs two small grids on CPU and CUDA with serial
OpenFOAM.

.. code-block:: console

   $ make perf-benchmark PERF_ARGS="--steps 5 --cpu-threads 1" BENCHMARK_ARGS="--resolution 5,2,2 --resolution 8,3,3 --openfoam-serial"

Set ``PERF_DEVICES=cpu`` or ``PERF_DEVICES=cuda`` to select one device.
Use ``--without-openfoam`` to skip the external solver. ``make perf-openfoam``
requires OpenFOAM on the shell path and runs only that solver.
For parallel OpenFOAM, gridfoam defaults to as many CPU threads as MPI ranks.

Keep and share results
----------------------

Each invocation creates ``tests/profile/outputs/benchmark/<run-id>/``.
The ID combines a UTC timestamp, commit prefix and unique suffix.
The directory contains ``summary.json``, a CSV table, a scaling plot for
successful points and the detailed per-point JSON files. The overview lists
skips and failures. Only complete measurements enter performance history.
A modified checkout is marked as such. Record a clean checkout for
reproducible comparisons.

Local builds read these runs along with any summaries in ``docs/benchmarks/``.
To share one run, replace ``<run-id>`` with the directory name shown
in the benchmark output.

.. code-block:: console

   $ make perf-export RUN=<run-id>

Review the summary, including the hardware details, before committing it.
The export copies only that JSON file. Rebuilding documentation counts the
same ID once. Set ``GRIDFOAM_BENCHMARK_DIR`` to use a different local
directory for measuring, exporting and rendering. CI reads committed
summaries only. Building this section never runs the benchmark.
