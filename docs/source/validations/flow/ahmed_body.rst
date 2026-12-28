Ahmed body drag at 25 degrees
=============================

The last 50 iterations give a nearly constant mean drag coefficient of
0.531. This is **77.6% higher** than the wind-tunnel reference. The
current setup is unsuitable for quantitative drag prediction.

Results
-------

.. csv-table::
   :file: /_static/validations/flow/ahmed_body/drag.csv
   :header-rows: 1

.. figure:: /_static/validations/flow/ahmed_body/drag.png
   :width: 100%
   :align: center
   :alt: SST drag history and the lower measured drag coefficient

   The shaded interval determines the mean. Peak-to-peak variation describes that interval only.

Setup
-----

The :doc:`../../examples/external` SST example uses a 25-degree rear
slant, a 40 m/s free stream, a 1.044 m body and a reference frontal area
of 0.112 m². The Reynolds number based on length is 2.78 million.
The bundled ``history.csv`` holds the iteration and drag columns from
the saved 500-step run of ``examples/ahmed_body_rans``.

Limitations
-----------

This is a diagnostic comparison. The default command checks the
recorded series and reports the discrepancy. It imposes no acceptance
band on drag and does not run the three-dimensional solver. A small
variation in drag does not establish grid independence. Check the
geometry, wall treatment, wake resolution and force integration before
attributing the difference to any one cause.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m validations.flow.ahmed_body.run

To compare a fresh run, first select a device with enough memory.
The second command updates the local figure and table.

.. code-block:: console

   $ uv run python -m examples.ahmed_body_rans.gridfoam.run
   $ uv run python -m validations.flow.ahmed_body.run --coefficients examples/ahmed_body_rans/gridfoam/outputs/coefficients.csv

References
----------

* Meile et al. (2011), `Ahmed body experiments at Graz, Figure 4
  <https://akademiabaru.com/submit/index.php/cfdl/article/download/3333/2364#page=5>`_.
* `Reported 25-degree comparison at 40 m/s
  <https://journals.iium.edu.my/ejournal/index.php/iiumej/article/download/679/486/3904#page=5>`_.
