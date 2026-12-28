# motorBike benchmarks and profiles

All tools measure the same laminar motorBike case,
`tests/profile/data/config.yaml`: mesh generation, initialization and a
fixed number of SIMPLE iterations (`case.run_case`). Overrides such as
`--steps`, `--end-time`, `--resolution` and `--cpu-threads` are applied
in memory; the YAML file is never rewritten.

```bash
make perf-benchmark  # OpenFOAM + gridfoam CPU/CUDA resolution sweep
make perf-openfoam   # OpenFOAM sweep only (fails if OpenFOAM is missing)
make perf-time       # pyinstrument per device
make perf-memory     # pytest-memray per device
make perf-all        # perf-benchmark, perf-time and perf-memory

# Compare serial OpenFOAM with single-threaded gridfoam
make perf-benchmark BENCHMARK_ARGS=--openfoam-serial

# Run two small CPU cases
make perf-benchmark PERF_DEVICES=cpu PERF_ARGS='--steps 2 --cpu-threads 4' \
    BENCHMARK_ARGS='--resolution 5,2,2 --resolution 10,4,4 --without-openfoam'
```

Each gridfoam point runs `test_motorBike.py::test_benchmark_motorbike` in
a fresh pytest-benchmark process; CUDA tests carry the `gpu` marker.

## Fair comparison with OpenFOAM

- `fvSchemes` and `fvSolution` of `data/config.yaml` equal those of
  `examples/motorBike_laminar/openfoam/system` (tolerances, relTol,
  SIMPLEC, relaxation, default L1 residual norm). Keep them in sync.
- OpenFOAM runs on `numberOfSubdomains` MPI ranks of
  `system/decomposeParDict.6`, or in one process with `--openfoam-serial`
  (`Allrun -serial`: no decomposition or reconstruction). Without
  `--cpu-threads`, `make perf-benchmark` gives gridfoam on CPU the same number
  of torch threads (one when serial); the rank or thread count is the
  `cpu_threads` column.
- `mean_s` is end-to-end: for OpenFOAM the whole `Allrun` (snappyHexMesh,
  decomposition, potentialFoam, simpleFoam, reconstruction, VTK), for
  gridfoam mesh, initialization and the steps. `solve_s` is the solver
  alone: the last `ExecutionTime` of `log.simpleFoam` (rank-0 CPU time,
  including simpleFoam start-up) and the timed SIMPLE loop of gridfoam.
  Compare solvers with `solve_s` / `solve_per_step_s`.

## Local history

A sweep discards one warm-up and measures five rounds per point by default.
Use `--rounds` to change the count. The CLI reports the change in median
solve time per step since the last successful run under matching conditions.
A slowdown above 20% is a prompt to rerun on an idle machine.

Each sweep prints its run directory. Keep the full results locally. To
include a measurement in the shared docs, copy only the summary and review
its hardware and commit metadata before adding the file to Git.

```bash
make perf-export RUN=<run-id>
GRIDFOAM_SKIP_VALIDATION_PLOTS=1 make docs
```

Open `docs/build/performance/index.html` to browse measurements. Once the
site exists, a new local sweep updates just its data. Reload the page.
Local builds include both the local runs and the summaries in `docs/benchmarks/`,
deduplicated by run ID. CI only reads the committed summaries. No benchmark
job or external storage is required.

Set `GRIDFOAM_BENCHMARK_DIR` to change the local root for all three commands.
The benchmark option `--output` overrides that root for one sweep.

## Outputs

- `outputs/benchmark/<run-id>/`: one pytest-benchmark JSON per gridfoam point,
  one JSON per OpenFOAM resolution, `cells_vs_time.csv`,
  `cells_vs_time.png` (wall time and solver time against cell count per
  solver, device and thread count) and `summary.json`. The overview plot
  uses means. The [Performance pages](../../docs/source/performance/index.rst)
  use the median solver time per step and show the spread between rounds.
- `outputs/time/{device}/`: `profile.html` (pyinstrument), `config.json`
  and `summary.json`.
- `outputs/memory/{device}/`: the memray capture `host-*.bin`, its flame
  graph `host.html`, `config.json` and `summary.json` (with CUDA peak
  memory on `cuda`).
- `outputs/{time,memory}/summary.json`: requested and completed devices.

## OpenFOAM

OpenFOAM runs only when `blockMesh` is on `PATH`. `Allrun`, `Allclean`,
`system`, `constant` and `0.orig` of `examples/motorBike_laminar/openfoam`
are copied to a temporary directory beside a `data` symlink, and the copy's
`blockMeshDict` resolution and `controlDict` endTime are patched. The
example directory is never modified. Without OpenFOAM, `make perf-benchmark`
prints a message and continues with gridfoam; `--without-openfoam` skips it.

## Solver baseline

Run each device in a fresh process on Linux or macOS. Keep the resolution,
precision, solver settings, steps and thread count fixed across revisions.

```bash
python -m tests.profile.baseline --steps 2 --output cpu.json
python -m tests.profile.baseline --steps 2 --device cuda --output cuda.json
```

The default is one CPU thread, one discarded warm-up, then five samples.
Mesh time is part of setup time. The solve median covers only the SIMPLE
loop. Compare the sum of scalar linear iterations in each sample too.
Peak RSS includes the entire process and warm-up. CUDA peak allocation is
reset after warm-up. An unavailable CUDA device reports zero samples.
