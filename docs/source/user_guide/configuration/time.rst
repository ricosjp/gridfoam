.. _user-time:

Time and output
===============

Choose the run length in ``simulator.control``. The cavity advances
from zero to 0.5 in 100 steps of 0.005. It saves a result every 20 steps.

.. literalinclude:: ../../../../examples/cavity/gridfoam/case.yaml
   :language: yaml
   :start-at: control:
   :end-before: # system/fvSchemes
   :dedent: 2

Run length
----------

For PISO and PIMPLE, ``deltaT`` is the time-step size and ``endTime`` is the
simulation end time. For SIMPLE, use ``deltaT: 1.0`` and set ``endTime`` and
``writeInterval`` to whole iteration counts. Leave ``adjustTimeStep`` off.
SIMPLE can stop before ``endTime`` if the :doc:`convergence` criteria are satisfied.

For adaptive transient flow stepping, set ``adjustTimeStep: true`` and
provide ``maxCo``. Otherwise the runner uses ``deltaT``, shortening the final
step if needed to reach ``endTime``.

Write schedule
--------------

With ``writeControl: timeStep``, ``writeInterval`` is a positive integer
number of steps. ``runTime`` schedules output by simulation time.
``adjustableRunTime`` also shortens steps to land on the write times.
The runner writes the final state when the run ends or SIMPLE converges.

Set the output destination under ``simulator.control.output``. Change
``output_dir`` when you want to keep separate runs. If ``overwrite_file`` is
false, the runner rejects an existing output series before starting.
The default is ``overwrite_file: true``. To save additional derived fields,
list their names in ``export_field_names``. A field with ``export: false``
in its conditions stays excluded.

For VTK export after an early exit, see :doc:`../troubleshooting`. The schedule
here applies to ``Runner``. A ``FlowProblem`` uses the stopping rules
passed to ``solve()`` and keeps the result in memory.
