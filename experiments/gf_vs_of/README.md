# gridfoam and OpenFOAM field comparisons

Run the commands from the repository root. For plots from existing examples,
use this command alone. It reads the saved results in place and runs no solvers.

```sh
make experiment-gf-vs-of-plot EXPERIMENT_ARGS="--from-examples --show-edges"
```

The figures go to `experiments/gf_vs_of/outputs/plots/examples/<case>/`.
The label “saved examples” identifies results from the original inputs.
The corrections below apply when running new pairs.

## Configure cases

Both commands read [parameters.yml](parameters.yml). The supplied settings
keep `gridfoam: true` and `openfoam: false` for all ten cases. Use the run
target to update gridfoam and the plot target to compare saved results.

```sh
make experiment-gf-vs-of EXPERIMENT_ARGS="--dry-run"
make experiment-gf-vs-of EXPERIMENT_ARGS="--cases cavity"
make experiment-gf-vs-of-plot EXPERIMENT_ARGS="--cases cavity --show-edges"
```

To register an example that uses an existing solver and mesh workflow,
append an entry under `case` using its directory name in `examples/`.
Copy a similar case to keep its field and mesh settings.

```yaml
  - name: my_cavity
    slice_modes: [xy]
    slice_origin: [0.05, 0.05, 0.005]
    openfoam: false
    gridfoam: true
    closed: true
```

- Each `true` switch runs that solver from scratch every time, even when the
  inputs are unchanged. A `false` switch leaves its results untouched. Set
  both to `false` to keep a case for plotting only. Plotting never runs a solver.
- `slice_origin` is [x, y, z] in metres. The `xy`, `xz` and `yz` cuts use
  the z, y and x coordinates, respectively. Optional `window` sets
  [xmin, xmax, ymin, ymax] and `height` limits z to [0, height].
- `fields` defaults to `[U, p]`. Set `closed: true` to remove the mean
  pressure on a closed uniform grid. `n_cells_between_levels` overrides
  the gridfoam mesh setting for this experiment.
- The runner reads `gridfoam/case.yaml` and the OpenFOAM application from
  `openfoam/system/controlDict`. Cases with different mesh preparation
  steps or solver requirements may need changes in `run.py`.

Both targets accept `--parameters PATH` for a separate YAML file, `--cases`,
`--exclude` and `--output`. Each list of names is space separated.
The default output root is `experiments/gf_vs_of/outputs`.

## Run a fresh comparison

If there are no saved OpenFOAM results, source the OpenFOAM environment
(tested with v2412). Set `openfoam: true` in YAML or pass `--solver` to
override both switches for the selected cases on this invocation.

```sh
make experiment-gf-vs-of EXPERIMENT_ARGS="--cases cavity heated_cavity --solver all"
make experiment-gf-vs-of-plot EXPERIMENT_ARGS="--cases cavity heated_cavity --show-edges"
```

Without `--cases`, `--solver all` schedules up to 20 simulations including
the large vehicle and cylinder cases. Use `--solver gridfoam` or
`--solver openfoam` to request one solver. The runner uses CPU for
gridfoam and serial OpenFOAM. Select `--device cuda` for gridfoam on GPU.

The runner stages the example inputs in a clean `runs/<case>/<solver>/`.
It replaces the previous result for that solver on success. If a rerun
raises an error, the runner restores the previous directory and reports
where it saved the failed attempt. The original `examples/` remain intact.
Use `--dry-run` to preview replacements or a different `--output` to keep
separate runs. Pass the same root when plotting. Results for new pairs
go to `plots/<case>/`.

The plot target prefers completed runs for each solver. When a disabled
solver has no run directory, it reads that solver's saved example.
An incomplete run directory raises an error. Plots that combine a new run
with a saved example go to `plots/mixed/<case>/`. Check the figure title
and the `saved_examples` column in `metrics.csv` for the source. Archived
inputs may differ from the staged inputs. Use `--from-examples` to read
both solvers from the original examples regardless of the switches.

## What is compared

| Case | Physical problem | Compared fields and cut |
| --- | --- | --- |
| `cavity` | Unit-speed lid, side 0.1 m, Re = 10, t = 0.5 s | U and p at z = 0.005 m |
| `cavity_with_baffle` | Same cavity with a stationary wall at x = 0.05 m up to y = 0.05 m | Same cut, no smoothing through the wall |
| `conduction` | Steady slab with T = 0 and 1 at the ends, diffusivity 1. Zero buoyancy in gridfoam and laplacianFoam give the same temperature equation | T at z = 0.05 m and the linear profile |
| `heated_cavity` | Hot left wall, cold right wall, insulated horizontal walls, Ra = 1000, Pr = 0.71 | U, reduced pressure p_rgh and T at z = 0.05 m |
| `hagen_poiseuille` | Planar channel from rest, length 20 m, height 8 m, kinematic pressure drop 2 m²/s², ν = 0.1 m²/s | U and p at z = 0.5 m and the transient velocity profile at x = 10 m |
| `motorBike_laminar` | 20 m/s inlet and moving ground, ν = 0.1 m²/s | U and p at z = 1 m and y = 0 |
| `motorBike_rans` | Same geometry and speed with k–ω SST, ν = 1.5 × 10⁻⁵ m²/s | Same cuts with k, ω and νₜ |
| `ahmed_body` | 25° rear slant, 40 m/s inlet and stationary ground, ν = 0.1 m²/s | U and p at z = 0.2 m and y = 0 |
| `ahmed_body_rans` | Same geometry and speed with k–ω SST, ν = 1.5 × 10⁻⁵ m²/s | Same cuts with k, ω and νₜ |
| `cylinder` | The example cylinder at (0, 0.6) m, D = 1 m, Re = 100, Δt = 0.05 s | Instantaneous U and p at z = 0, default t = 150 s |

Both RANS inlets use k = 0.24 m²/s² and ω = 1.78 s⁻¹. Each vehicle
comparison uses 500 SIMPLE iterations. This is a fixed iteration budget.
Agreement at that point does not establish convergence. The cylinder wake
can differ in shedding phase at the same time. Its example domain and mesh
are independent of the `re_vs_cd` experiment.

The run target applies these changes to the staged copies.

- Use common end time, time step and write intervals. Use fixed Δt = 0.05 s
  in the planar channel so both solvers take 4000 steps to 200 s. The
  analytical startup solution includes the decaying odd sine modes. The
  steady peak velocity of 8 m/s is approached asymptotically.
- Allow up to 1000 iterations for the heated cavity with residual tolerances
  of 10⁻⁴. Show the actual final iteration of each steady solve.
- Use bounded upwind convection in both vehicle solvers and ordinary upwind
  for the transient cylinder. Set the vehicle pressure field relaxation to
  0.3 and the equation relaxation to 0.7 (0.5 for `motorBike_rans`).
  Both solvers use the same source surface and nominal background grid.
  Their wall representations and near-wall meshes differ.
- Limit boundary face skewness to 4 when generating the motorBike mesh.
  The runner reads the `checkMesh` verdict and stops before solving if it
  cannot confirm a pass. For archived results, the plots flag failed
  checks and the CSV records `passed`, `failed` or `unknown` from the log.
- Set Fluxel `n_cells_between_levels` to **1** for both motorBike cases and
  the cylinder, and **2** for both Ahmed body cases. These values were
  selected by comparing local cell sizes against the OpenFOAM meshes.
  The five uniform grids keep the gridfoam default of zero. OpenFOAM
  retains its own `nCellsBetweenLevels` settings.

## Read the figures

Each `xy.png`, `xz.png` or `yz.png` shows gridfoam, OpenFOAM and the absolute
difference. The first two panels use their own mesh polygons with a common
scale for each field. Use `--show-edges` to see the mesh. Pressure is
kinematic. Closed cavities have an arbitrary pressure offset, so each
volume mean is subtracted. In the heated cavity, gridfoam writes the solved
reduced pressure as `p` and OpenFOAM writes it as `p_rgh`. The external-flow
pressure scale uses an inverse hyperbolic sine transform to keep both wake
variations and extrema visible. The ω scale is logarithmic. Difference
color bars use square-root spacing with ticks in the original units.

- On the five uniform single-layer grids, the comparison pairs cell centers
  one-to-one. The baffle is drawn on all panels.
- On independent external meshes, the gridfoam snapshot identifies fluid
  connected to the inlet without crossing immersed faces. Shared vertices
  are merged after excluding the solid. Both 3D fields are interpolated at
  the same pixel centers, using OpenFOAM vertex values when available.
  White regions outside the common fluid are excluded from statistics.
  The speed difference uses the magnitudes of the interpolated vectors.
  The two meshes still resolve the flow differently. For example, faint
  lines can follow the refinement box in the full cylinder domain. Read
  those differences alongside the native mesh cuts. Sampling at shared
  coordinates cannot separate mesh, interpolation and solver effects.
- `xy_velocity.png` and `xz_velocity.png` show the norm of the vector
  difference and the angle between velocities. Angles are undefined where
  either speed is at most 10⁻⁸ of the largest sampled speed.
- `profile.png` compares each solver to the analytical solution for the
  slab or the channel. The channel profile averages the two cell columns
  adjacent to the midsection.
- `metrics.csv` records valid and total sample counts, mean absolute
  difference, RMS difference and maximum absolute difference per field and
  cut. These are equal-area samples within the plotted window. For errors
  relative to the analytical solution, see the right panel in `profile.png`.

Time selection uses the gridfoam cells PVD and OpenFOAM VTM series. The
default transient plot requires matching final times. Request a shared
saved time or the entire domain with

```sh
make experiment-gf-vs-of-plot EXPERIMENT_ARGS="--cases cylinder --time 100 --full-domain"
```

These variants use subdirectories `t_<time>/` and `full/`. Reading a saved
external case also requires the matching gridfoam `snapshots/grid_*.npz`.
