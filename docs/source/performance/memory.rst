Memory usage
============

Each gridfoam point runs in a fresh process. Host memory is the peak
resident set size (RSS), including imports, setup and warm-up. CUDA memory
is the peak allocation reported by PyTorch after the warm-up.

.. raw:: html

   <div class="gf-perf" data-view="memory"></div>

The host and CUDA peaks can occur at different times. They measure separate
memory pools. OpenFOAM memory is not collected.
