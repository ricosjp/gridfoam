<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/source/_static/logo_dark.svg" />
    <img src="docs/source/_static/logo_light.svg" alt="gridfoam logo" width="120" />
  </picture>
  <h1>gridfoam</h1>
  <p><strong>Differentiable fluid simulation on hierarchical grids.</strong></p>
  <p>
    OpenFOAM-style finite-volume CFD on Fluxel octree meshes, built natively on PyTorch for CPU, CUDA, automatic differentiation, and adjoint optimization.
  </p>
  <p>
    <a href="#quickstart">Quickstart</a> ·
    <a href="#why-gridfoam">Features</a> ·
    <a href="#verification-and-validation">Verification &amp; Validation</a> ·
    <a href="#explore-the-repository">Explore</a> ·
    <a href="#interactive-code-tours">Code Tours</a> ·
    <a href="#development-and-documentation">Development</a>
  </p>
</div>

<p align="center">
  <img src="docs/source/_static/readme/motorbike_flow.webp" alt="3D RANS kOmegaSST flow around a motorbike on a 2:1 Fluxel octree mesh with velocity streamlines" width="100%" />
  <br />
  <sub>
    3D steady RANS (<code>kOmegaSST</code>) flow around a motorbike on a 2:1 refined Fluxel octree mesh with velocity streamlines (see <a href="examples/motorBike_rans/"><code>examples/motorBike_rans</code></a>).
  </sub>
</p>

---

## Why gridfoam?

- **Familiar CFD, modern stack** — Configure meshes, `fvSchemes`, `fvSolution`, and boundary conditions in OpenFOAM-style YAML, and execute on CPU or CUDA with PyTorch tensors.
- **Hierarchical grids and immersed boundaries** — Refine Fluxel octrees around STL geometry. The axis-projected method supports open sheets such as the [cavity baffle](examples/cavity_with_baffle/), prescribed motion (`update_ib`) and dynamic remeshing (`remesh`). It solves every region separated by the surface.
- **Flow and heat transfer** — Run steady `SIMPLE` or transient `PISO` and `PIMPLE` cases. Models include RANS, LES, non-Newtonian viscosity, Boussinesq buoyancy, heat conduction and radiation.
- **Differentiable flow** — Use `FlowProblem.solve` for laminar Newtonian flow on a fixed grid. Differentiate a sequence of updates or a converged SIMPLE solution. The [differentiation guide](docs/source/user_guide/differentiation.rst) covers supported inputs and solver settings.
- **Numerical checks** — Compare solutions, convergence rates and gradients against reference values. See [accuracy and limitations](docs/source/user_guide/numerical_validation.rst) for how to interpret the results.
- **Extensions** — Supply custom equations, schemes, boundary conditions, linear solvers or algorithms to `Runner.prepare(...)`. Start with the [extension examples](examples/extending/README.md).

## Quickstart

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

### 1. Install

Choose the PyTorch extra that matches your hardware (`cpu`, `cu118`, or `cu124`):

```bash
uv sync --extra cpu --group dev    # or --extra cu124 for CUDA
```

### 2. Run a simulation

Run the lid-driven cavity case from the repository root (if using CPU, set `simulator.device: cpu` in `examples/cavity/gridfoam/case.yaml`):

```bash
uv run python -m gridfoam.runner examples/cavity/gridfoam/case.yaml
```

Or invoke it directly from Python:

```python
from gridfoam.runner import Runner

result = Runner.from_config("examples/cavity/gridfoam/case.yaml").run()
velocity = result.velocity  # CellField backed by a PyTorch Tensor
```

Snapshots are written during the run and converted to VTK (`.pvd` / `.vtu`) for inspection in ParaView.
The [Python usage guide](docs/source/user_guide/usage.rst) shows how to inspect each step, change the initial fields, and compute gradients.

### 3. Differentiate & optimize

Try gradient-based optimization through unrolled SIMPLE iterations or a converged fixed-point adjoint:

```bash
uv run python -m examples.optimize.lid_velocity.run
uv run python -m examples.optimize.simple_fixed_point
```

See the [configuration guide](docs/source/user_guide/configuration.rst) to adapt a case, the [example catalogue](docs/source/examples/index.rst) to choose another one, or [troubleshooting](docs/source/user_guide/troubleshooting.rst) if a run fails.

## Verification and validation

Verification checks the numerical method against analytical solutions, expected convergence rates, conservation laws and finite-difference gradients. Validation compares specific simulations with published benchmarks.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="validations/flow/ghia_re1000/plots/centerlines.png" alt="Lid-driven cavity Re=1000 compared with Ghia et al." />
      <br />
      <sub><strong>Validation:</strong> Lid-driven cavity at Re = 1000 vs. Ghia et al. (1982)</sub>
    </td>
    <td align="center" width="50%">
      <img src="verifications/gradients/adjoint_gradient/plots/taylor.png" alt="FixedPointAdjoint gradient verification against central finite differences" />
      <br />
      <sub><strong>Gradient verification:</strong> <code>FixedPointAdjoint</code> vs. central finite differences (slope 2)</sub>
    </td>
  </tr>
</table>

Run the suites locally with `make verify` and `make validate`.

## Explore the Repository

| Directory | What you'll find |
| --- | --- |
| [`examples/`](examples/) | Laminar & RANS flows (cavity, cylinder, Ahmed body, motorBike), heat transfer, moving boundaries, sensitivity analysis, and optimization |
| [`examples/extending/`](examples/extending/README.md) | Plug-in templates for custom equations, FV schemes, boundary conditions, linear solvers, turbulence models, algorithms, physics modules, regions, and writers |
| [`assets/`](assets/README.md) | Minimal starter YAML cases (laminar, heat transfer, RANS) to copy and adapt |
| [`verifications/`](verifications/) | Checks against exact answers: analytical/manufactured solutions, orders of accuracy, conservation, and gradients |
| [`validations/`](validations/) | Comparisons against experiments, empirical correlations, and published CFD benchmarks |
| [`experiments/`](experiments/) | Numerical experiments (e.g., NACA 0012 at Re = 6 × 10⁶) and [Re–Cd comparisons with OpenFOAM](experiments/re_vs_cd/README.md) |
| [`tests/profile/`](tests/profile/README.md) | CPU and CUDA resolution benchmarks and time/memory profiling tools |

## Interactive Code Tours

Use [CodeTour](https://marketplace.visualstudio.com/items?itemName=vsls-contrib.codetour) in your editor to follow a working example. Start with **01** to run a cavity, **03** to compute a gradient or **04** to trace a simulation step. [Browse all eight tours in English and Japanese](.tours/README.md).

## Development and Documentation

To work on gridfoam itself, follow the [development setup](docs/source/contributor_guide/development_setup.rst) and read the [architecture overview](docs/source/contributor_guide/architecture/index.rst).

[Performance](docs/source/performance/index.rst) tracks local motorBike runs across revisions. Run `make perf-benchmark` to record a sweep and `make docs` to view the results in `docs/build/performance/index.html`.

Run `make help` from the repository root to list commands by task. Use `make test-cpu` for the default tests and `make lint` for static checks.

With the documentation dependencies installed, build the Sphinx docs locally.

```bash
make docs
# then open docs/build/index.html
```

## License

Licensed under the [Apache License 2.0](LICENSE).
