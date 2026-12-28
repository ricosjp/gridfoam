Performance
===========

The motorBike benchmark measures a fixed number of SIMPLE steps. Each run
records the mesh size, hardware and timings. Repeating the same commit
adds another observation.

.. raw:: html

   <div class="gf-perf" data-view="overview"></div>
   <noscript>Enable JavaScript to browse the recorded runs.</noscript>

Explore the results
-------------------

.. toctree::
   :maxdepth: 1

   history
   cpu-gpu
   openfoam
   memory
   methodology

Record a local run
------------------

From the repository root, start with a small CPU case. Build the docs once
to see the result alongside published measurements.

.. code-block:: console

   $ make perf-benchmark PERF_DEVICES=cpu PERF_ARGS="--steps 5 --cpu-threads 1" BENCHMARK_ARGS="--resolution 5,2,2 --without-openfoam"
   $ GRIDFOAM_SKIP_VALIDATION_PLOTS=1 make docs

Later sweeps refresh the local charts automatically. Reload the page to
see the new run. The :doc:`methodology` page describes the full sweep,
measurement conventions and how to share a selected run.
