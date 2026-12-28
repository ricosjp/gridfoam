# Drag versus Reynolds number

Use this local experiment to compare gridfoam with OpenFOAM on the same
geometry, check an isolated-body drag correlation, or measure mesh sensitivity.
Run the commands from the repository root. The solvers can be expensive.
Neither CI nor the documentation build launches them.

## Start with one pair

Use the project development environment. For OpenFOAM, source its shell
environment first. The examples below were checked with OpenFOAM v2412.
The first command prints the planned jobs without writing any results.

```sh
make experiment-re-vs-cd EXPERIMENT_ARGS="--cases sphere --re 10 --solver all --dry-run"
make experiment-re-vs-cd EXPERIMENT_ARGS="--cases sphere --re 10 --solver all"
make experiment-re-vs-cd-plot
```

Open `outputs/comparison/report.csv`, `sphere.png` and
`sphere_coarse_re_10.png` under this directory. The first figure shows total
drag, relative difference, pressure drag and viscous drag. The component
panels share a vertical scale. Hollow markers denote periodic means.
The second shows lift, drag and the residual
histories, including rejected runs. Check the status before interpreting a
small difference.

The run command defaults to gridfoam on CPU. Select `--device cuda` for
gridfoam on CUDA or `--solver openfoam` for OpenFOAM alone. Without filters
the driver covers all three shapes at Re 0.5, 1, 2, 5, 10, 20, 40 and 100.
Use `--steps 2 --output /tmp/drag-check` for a short installation check.
Expect a `short history` status. Pass the same `--output` and `--study`
to the plotting command.

## Choose the comparison

| Study | Quantity compared | Denominator of the percentage difference |
| --- | --- | --- |
| `comparison` (default) | gridfoam and OpenFOAM on a matched domain and nominal grid spacing | OpenFOAM Cd at the same Re and mesh level |
| `validation` | Each solver on a larger domain with an empirical correlation | Sphere or circular cylinder correlation at the same Re |
| `grid` | Each solver across three surface resolutions | That solver's own D/32 Cd at the same Re |

```sh
make experiment-re-vs-cd EXPERIMENT_ARGS="--study validation --cases sphere cylinder --re 10 20 40 --solver all"
make experiment-re-vs-cd-plot EXPERIMENT_ARGS="--study validation"
make experiment-re-vs-cd EXPERIMENT_ARGS="--study grid --cases cylinder --re 20 --solver all"
make experiment-re-vs-cd-plot EXPERIMENT_ARGS="--study grid"
```

A percentage is 100 × (Cd / baseline − 1). A negative value means less drag
than the specified baseline. Missing baselines, rejected results and the
baseline itself have blank differences. There is no cube correlation.
A fine-grid result can still contain discretization and domain errors.
Compare the three values before drawing conclusions about grid convergence.

All lengths use the unit diameter D or the cube side length. The standard
and grid studies span x from −8D to 16D and y from −4D to 4D. Validation
extends these limits to −15D, 30D and ±15D. For spheres and cubes the
z extent matches y. The centered cylinder spans a 1D-thick slab with slip
ends and extends beyond both ends. Its blockage is 12.5% in the standard
domain and 3.33% in validation. Check domain sensitivity at low Re.
The larger box still has finite boundaries.

Select one or more `--mesh coarse medium fine` levels. The grid study defaults
to all three, other studies to coarse. The D/2 base spacing is refined
to a target surface spacing of D/8, D/16 or D/32. The wake box is one
level coarser. Axis-projected immersed surfaces and snapped body-fitted
cells have different face locations and cell counts.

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

Each solver writes to
`<output>/<study>/<mesh>/<shape>/<solver>/re_<Re>/`. The driver refuses
to overwrite a run directory. Choose a fresh output root when repeating a
condition. The report reads only completed `summary.json` files and their
`history.csv` files. It checks the mesh labels, geometry digest and input
conditions before combining results. Legacy final-row outputs stay separate.
The original solver files remain available for inspection.

Set the input directory for the optional residual and slice views to the
study and mesh of interest. The default is `outputs/comparison/coarse`.

```sh
export GRIDFOAM_DRAG_INPUT=experiments/re_vs_cd/outputs/comparison/coarse
uv run python -m experiments.re_vs_cd.plot_diagnostics --cases sphere --re 10
uv run python -m experiments.re_vs_cd.plot_slices --cases sphere --re 10
```

Snapshots contain the final fields. The transient slice is instantaneous.
Use the force history for a cycle average. Output labels in the PVD and
OpenFOAM time directories use physical time for transient fields.
