# Drag versus Reynolds number

Compare gridfoam, OpenFOAM and empirical drag correlations using one set
of simulations. Run the commands from the repository root in the development
environment. Source the OpenFOAM shell environment before running both
solvers. The examples use OpenFOAM v2412.

## Run and plot

```sh
make experiment-re-vs-cd EXPERIMENT_ARGS="--dry-run"
make experiment-re-vs-cd
make experiment-re-vs-cd-plot
```

The first command previews the plan. The second runs up to **48 simulations**
on the **medium** mesh (D/16 at the surface). It covers three shapes
(sphere, circular cylinder and cube), eight Reynolds numbers (0.5, 1, 2, 5,
10, 20, 40 and 100) and two solvers. The last command plots the saved
results. Evaluating the correlations requires no additional simulations.

For just one pair, run
`make experiment-re-vs-cd EXPERIMENT_ARGS="--cases cylinder --re 20"`.
Use `--solver gridfoam` or `--solver openfoam` for one solver.
Gridfoam uses CPU by default and accepts `--device cuda`.

### Re–Cd curves

Open `outputs/plots/medium/re_vs_cd.png` under this directory. Each shape
has a log–log panel with both solvers. Dashed lines show the sphere and
cylinder correlations listed below. There is no cube correlation. Hollow
markers denote periodic means. Only accepted Cd values appear on the curves.

The same command writes `report.csv` and one detail figure per shape
(e.g. `cylinder.png`) beside the overview. The detail panels show gridfoam
relative to OpenFOAM, both solvers relative to the correlation, and the
pressure and viscous contributions to Cd. Each percentage is
100 × (Cd / baseline − 1). Missing baselines, rejected results and the
baseline itself have blank differences.

### Velocity and pressure on mesh slices

```sh
make experiment-re-vs-cd-plot EXPERIMENT_ARGS="slices --cases cylinder --re 20 --plane xy xz --show-edges"
```

Open `outputs/plots/medium/slices/cylinder_re_20_xy.png` and
`cylinder_re_20_xz.png`. Each figure compares speed |U| and pressure p
on the two solvers' native cells with a shared color scale per field.

For the difference column, the plotter removes immersed solid cells from
gridfoam, merges coincident vertices and averages adjacent fluid cell values
at each vertex. It uses the OpenFOAM reader's vertex fields. It then
interpolates both 3D velocity vectors and pressures onto the same uniform
set of points on the plane. Speed is computed after interpolation. The
figure shows the absolute differences in speed and pressure only where both
meshes contain fluid, excluding the nominal body. The difference colors
use a square-root scale with labels in the original units.

The default cut is XY at z = 0. XZ cuts through y = 0. The view covers
−2D to 6D along x and ±2D transversely, clipped to the domain. Use
`--full-domain` to zoom out, `--show-edges` for mesh lines and
`--save-slices` to export each cut as VTP. Slices require both solvers'
final fields. PIMPLE plots show instantaneous fields at matching physical
times. Use the force history for cycle averages. The title flags an
incomplete Cd comparison if either run failed the acceptance checks.

### All plots for the default sweep

```sh
make experiment-re-vs-cd-plot EXPERIMENT_ARGS="all --show-edges"
```

The `all` view combines `drag` (the default), `slices` on both planes and
`diagnostics` on one mesh. To generate just the histories, use
`make experiment-re-vs-cd-plot EXPERIMENT_ARGS="diagnostics"`.
These views accept `--cases`, `--re` and `--mesh` and read all saved cases
and Reynolds numbers on `medium` by default. The drag report reflects the
latest selection. Replot without filters to restore the full report.
The `diagnostics` folder contains drag, lift and residual histories including
rejected runs, plus solver iterations and continuity errors when available.
Both solvers produce `solver_info.csv` and `continuity_error.csv` in the
run directory. OpenFOAM uses the same log pass for diagnostics and force
history. For existing runs, plotting can fill in missing diagnostic CSVs
from the saved SIMPLE or PIMPLE log.

### Optional mesh sensitivity check

Choose representative conditions separately. For a cylinder at Re 20
with both medium runs already complete, this adds four simulations.

```sh
make experiment-re-vs-cd EXPERIMENT_ARGS="--cases cylinder --re 20 --mesh coarse medium fine"
make experiment-re-vs-cd-plot EXPERIMENT_ARGS="grid --cases cylinder --re 20"
```

The D/2 base spacing is refined to D/8 for `coarse`, D/16 for `medium`
and D/32 for `fine`. The wake box is one level coarser than the surface.
The Fluxel `n_cells_between_levels` values in [parameters.yml](data/parameters.yml)
are **1** for the sphere and cylinder and **0** for the cube. They were
selected by comparing local cell sizes on the medium grid and stay fixed
across all three resolutions and Reynolds numbers. OpenFOAM keeps
`nCellsBetweenLevels 2`.
Immersed and body-fitted meshes differ in cell count and face locations.

The `grid` view reads all saved levels. It needs at least two levels for
the same shape, Re and solver. It writes `outputs/plots/grid/report.csv`
and a figure per condition. The horizontal axis is D/h at the surface.
The difference uses each solver's own D/32 result as its baseline. It
stays blank without an accepted fine result. The fine result can still
contain discretization and domain errors.

## Shared domain

All meshes and reports use the same domain. Lengths use the unit diameter D
or the cube side length. The box spans x from −15D to 30D and y from −15D
to 15D. For spheres and cubes the z extent matches y. The centered cylinder
spans a 1D-thick slab with slip ends and extends beyond both ends. Its
blockage is 3.33%. The finite boundaries can still affect drag at low Re.

## Interpret the measurements

Both solvers use a uniform inlet, slip lateral boundaries, a no-slip body,
an inletOutlet velocity and fixed pressure at the outlet. Density is one.
The shared inputs in [parameters.yml](data/parameters.yml) set ν = U D / Re
and Cd = Fx / (½ ρ U² A). The area is π/4 for the sphere and one for the
cube and the cylinder slab. Drag is along x and lift along y. The reported
pressure and viscous contributions must sum to Cd.

* **Steady SIMPLE** uses upwind convection and up to 5,000 iterations by
  default. The maximum initial velocity component residual and the first
  pressure solve's initial residual must both be at most 10⁻⁸. The Cd
  range from iteration n−100 through n must be at most 0.1% of the final
  positive Cd. Gridfoam checks the first pressure solve in the experiment
  driver because its built-in stop uses the final pressure corrector.
  If a solver exits before both checks pass, the history stays available
  and the comparison fields stay blank.
* **Cylinder above Re 47** uses PIMPLE, backward time stepping and
  linearUpwind convection. A transverse velocity of 0.2 U in the near
  wake seeds shedding. The default 4,800 steps at Δt U/D = 0.025 reach
  t U/D = 120. The final 40 units must contain at least five whole
  cycles between upward mean-lift crossings after at least 40 units of
  startup. The peak-to-peak lift must exceed 0.01. Relative ranges of
  cycle length, lift swing and mean drag must stay within 5%, 10% and
  1% of their respective means. The time averages integrate only complete
  cycles. St is the inverse of their mean dimensionless period.
  These thresholds are analysis choices. A velocity oscillation that dies
  away cannot establish periodic mean drag.

For the sphere, the [Clift, Grace and Weber correlation table](https://pure.tue.nl/ws/portalfiles/portal/2072058/405967.pdf#page=139)
uses log₁₀ Re. The implemented branches stop at Re 260. For the cylinder
the [Sucker and Brauer correlation](https://publikationen.bibliothek.kit.edu/1000034865/2576722#page=4)
describes a single cylinder in crossflow. See also the existing
[steady cylinder](../../validations/flow/cylinder/run.py) and
[vortex shedding](../../validations/flow/cylinder_shedding/run.py)
validation cases for independent checks.

## Inspect and repeat

Each solver writes to `<output>/runs/<mesh>/<shape>/<solver>/re_<Re>/`.
The driver checks the recorded inputs, geometry digest, gridfoam device
and history length before reusing a completed run. A rejected Cd still
counts as a completed run. An unfinished directory or incompatible inputs
stop the run. Choose a fresh `--output` root to repeat a condition or test
a changed solver. Pass the same root to the plot command. Plotting reads
only the shared `runs/` tree.

For a short installation check, add `--steps 2 --output /tmp/drag-check`
to the single-pair run. Expect a `short history` status. The final fields
and diagnostic histories are still available.
