Troubleshooting
===============

The case fails to start
-----------------------

**File or mesh path missing.** Run from the repository root. Paths inside
a case resolve from the working directory, even when you pass an absolute
path to the YAML file.

**CUDA unavailable.** Check ``simulator.device`` in the case. For CPU,
select ``cpu`` and install the CPU extra. See :doc:`running_cases`.

**Output already exists.** With ``overwrite_file: false``, a previous
snapshot, VTK file or report can trigger ``FileExistsError``. Choose a
new ``simulator.control.output.output_dir`` to keep both runs. The default
``overwrite_file: true`` allows replacing existing results.

**SIMPLE rejects the time settings.** Set ``deltaT: 1.0``, use whole
iteration counts for ``endTime`` and ``writeInterval``, and turn off
``adjustTimeStep``. See :doc:`configuration/time`.

The run ends at an unexpected step
----------------------------------

Check ``result.index`` and ``result.time`` together. SIMPLE counts outer
iterations and can end early when ``residualControl`` is satisfied.
PIMPLE uses this check within a time step and continues advancing time.
For a single linear solve, inspect ``result.records`` and the corresponding
entry in ``fvSolution.solvers``. See :doc:`configuration/convergence`.

Snapshots exist but ParaView has no collection
----------------------------------------------

The default writer converts snapshots to VTK when ``Runner.iterate()``
finishes. Breaking out of the loop skips that conversion. If at least one
field snapshot was saved, use the original runner's output settings to
export the series without rerunning the solver.

.. code-block:: python

   from gridfoam.io import export_snapshots

   cells, faces = export_snapshots(runner.config.simulator.control.output)
   print(cells)

Open the printed ``.pvd`` path. ``faces`` is ``None`` if no face data
was saved. A call to ``FlowProblem.solve()`` keeps all results in memory.

A gradient is missing or the solve raises an error
--------------------------------------------------

* **Initial field has no gradient.** In adjoint mode the initial fields
  serve as guesses. For sensitivities to the initial state, use unrolled
  updates with inputs that have ``requires_grad=True``. Run the solve
  with PyTorch gradient recording enabled.
* **Stopped early on relTol.** The implicit linear adjoint requires the
  absolute tolerance. Set ``relTol: 0`` on the relevant solver, including
  any active ``Final`` entry. Check whether ``maxIter`` allows it to converge.
* **FlowConvergenceError or AdjointConvergenceError.** Check which solve
  failed. The forward SIMPLE iteration uses ``convergence`` and the
  fixed-point adjoint uses ``backward``. Check the reported residual and
  iteration count before changing the limit in ``IterationControl``.

See :doc:`differentiation` for supported cases and stopping rules.
For renamed Python methods and classes, see :doc:`../release_notes/migration`.
