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
    <a href="#verified-numerics-and-exact-gradients">Verification &amp; Validation</a> ·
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
- **Hierarchical grids & topology-free immersed boundaries** — Build 2:1 locally refined Fluxel octrees directly around STL geometries. The axis-projected IBM never classifies cells as fluid or solid, so surfaces need no watertightness, consistent winding, or closed topology: every region a surface cuts off is solved, and zero-thickness open sheets act as baffles (see [`examples/cavity_with_baffle`](examples/cavity_with_baffle/)). Supports static walls, prescribed motion (`update_ib`), and dynamic remeshing (`remesh`).
- **Full incompressible physics** — Steady `SIMPLE` and transient `PISO` / `PIMPLE`; RANS (`kEpsilon`, `realizableKE`, `kOmegaSST`, `SpalartAllmaras`) and LES (`Smagorinsky`, `WALE`, `Sigma`); non-Newtonian viscosity models; Boussinesq buoyancy, heat conduction, and radiation.
- **End-to-end differentiable** — Backpropagate through implicit linear solves and unrolled flow iterations with `torch.autograd`, or compute memory-efficient steady-state gradients via `FixedPointAdjoint` for sensitivity analysis and optimization.
- **Verified & validated** — Tracked checks for formal 2nd-order spatial/temporal accuracy, analytical solutions, adjoint-vs-finite-difference agreement, and benchmarks from Ghia cavity to `kOmegaSST` Ahmed body, motorBike, and NACA 0012.
- **Layered & extensible** — Clean architecture enforced by `import-linter`, with plug-in interfaces in `Runner.prepare(...)` for custom equations, FV schemes, boundary conditions, turbulence models, linear solvers, and algorithms.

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

See the [quickstart](docs/source/user_guide/quickstart.rst), [configuration guide](docs/source/user_guide/configuration.rst), and [examples guide](docs/source/user_guide/running_cases.rst) for more cases and options.

## Verified Numerics and Exact Gradients

Every release tracks numerical verification (exact/manufactured solutions, convergence orders, conservation, and adjoint derivatives) alongside physical validation against published benchmarks.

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

Run the suites locally with `make verification` and `make validation`.

## Explore the Repository

| Directory | What you'll find |
| --- | --- |
| [`examples/`](examples/) | Laminar & RANS flows (cavity, cylinder, Ahmed body, motorBike), heat transfer, moving boundaries, sensitivity analysis, and optimization |
| [`examples/extending/`](examples/extending/README.md) | Plug-in templates for custom equations, FV schemes, boundary conditions, linear solvers, turbulence models, algorithms, physics modules, regions, and writers |
| [`assets/`](assets/README.md) | Minimal starter YAML cases (laminar, heat transfer, RANS) to copy and adapt |
| [`verifications/`](verifications/) | Checks against exact answers: analytical/manufactured solutions, orders of accuracy, conservation, and gradients |
| [`validations/`](validations/) | Comparisons against experiments, empirical correlations, and published CFD benchmarks |
| [`experiments/`](experiments/) | Numerical experiments (e.g., NACA 0012 at Re = 6 × 10⁶) and OpenFOAM comparisons |
| [`tests/profile/`](tests/profile/README.md) | CPU and CUDA resolution benchmarks and time/memory profiling tools |

## Interactive Code Tours

Walk through a case, its YAML schema, gradients, and every solver extension point directly in your editor with [CodeTour](https://marketplace.visualstudio.com/items?itemName=vsls-contrib.codetour). English and Japanese tours are paired side by side (`01 EN`, `01 JA`, …) under [`.tours/`](.tours/README.md).

## Development and Documentation

To work on gridfoam itself, follow the [development setup](docs/source/contributor_guide/development_setup.rst) and read the [architecture overview](docs/source/contributor_guide/architecture/index.rst).

With the documentation dependencies installed, build and browse the full Sphinx docs locally:

```bash
make document
# then open docs/build/index.html
```

## License

Licensed under the [Apache License 2.0](LICENSE).
