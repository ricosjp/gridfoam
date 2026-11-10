Case YAML templates
===================

Starter cases under ``assets/``, grouped by physics rather than by
solver name alone.

Layout
------

* ``laminar/`` — Stokes / laminar Newtonian flow

  * ``simple.yaml`` — steady SIMPLE
  * ``piso.yaml`` — transient PISO
  * ``pimple.yaml`` — transient PIMPLE

* ``heat/`` — Boussinesq heat transfer (needs ``properties.boussinesq``
  **and** field ``T``; ``T`` alone does not enable heat)

  * ``simple_conduction.yaml`` — ``beta = 0``, pure conduction
  * ``simple_boussinesq.yaml`` — differentially heated cavity
  * ``simple_wall_htc.yaml`` — HTC wall (``externalWallHeatFluxTemperature``)

* ``ras/`` — Reynolds-averaged turbulence

  * ``simple_k_epsilon.yaml``
  * ``simple_spalart_allmaras.yaml``

Copy a file, change the mesh / BCs / ``output_dir``, then run from the
repository root::

    uv run python -c "from gridfoam.runner import Runner; Runner.from_config('assets/...').run()"

Worked examples with OpenFOAM companions live under ``examples/``.
Benchmark checks live under ``validation/``.
