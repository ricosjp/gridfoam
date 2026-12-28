CPU vs GPU
==========

Compare gridfoam on CPU and CUDA within one sweep. A speedup above 1× means
CUDA took less time. Small meshes can spend more time launching kernels than
they save in parallel work.

.. raw:: html

   <div class="gf-perf" data-view="speed"></div>

Speedup is CPU median solve time divided by GPU median solve time for the
same root resolution, cell count and number of steps. Single-device runs
still show timings. The comparison excludes mesh generation and setup.
