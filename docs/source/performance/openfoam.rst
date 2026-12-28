Comparison with OpenFOAM
========================

Each point uses the **actual cell count** produced by its mesher. Matching
root resolutions can produce different meshes. Compare the trends over
cell count and check the thread or rank count in the table.

.. raw:: html

   <div class="gf-perf" data-view="openfoam"></div>

Gridfoam measures elapsed time for the SIMPLE loop with CUDA synchronized.
OpenFOAM reports rank-zero CPU time from the final ``ExecutionTime`` entry,
including solver startup. The two clocks and the mesh generators differ.
The table also shows elapsed time for the entire case. See :doc:`methodology`.
