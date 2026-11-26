# gridfoam: Differentiable fluid simulation on hierarchical grids

gridfoam is a finite-volume solver for incompressible flow on Fluxel
hierarchical grids. It supports steady and transient simulations with SIMPLE,
PISO, and PIMPLE, including immersed boundaries, heat transfer, and turbulence
models. PyTorch provides gradients for sensitivity analysis and optimization.

Start with the [quickstart](docs/source/user_guide/quickstart.rst) to install
gridfoam and run a lid-driven cavity on CPU. Then use the
[configuration guide](docs/source/user_guide/configuration.rst) to adjust the
case, or choose another simulation from [the examples guide](docs/source/user_guide/running_cases.rst).

- [`examples/`](examples/) — flow, heat transfer, moving boundaries, a hand-assembled equation and solver, sensitivity analysis, and optimization.
- [`assets/`](assets/README.md) — YAML cases to copy and adapt.
- [`verifications/`](verifications/) — checks against exact answers: analytical and manufactured solutions, orders of accuracy, conservation, and gradients.
- [`validations/`](validations/) — comparisons with experiments, correlations, and published benchmarks.
- [`experiments/`](experiments/) — numerical experiments and OpenFOAM comparisons.
- [`tests/profile/`](tests/profile/README.md) — CPU and CUDA benchmarks and profiling tools.

Code tours in [`.tours/`](.tours/README.md) walk through a case, its YAML, gradients, and the extension points for schemes, models, algorithms, and adjoints. English and Japanese copies are listed side by side (`01 EN`, `01 JA`, …). Open them with the [CodeTour](https://marketplace.visualstudio.com/items?itemName=vsls-contrib.codetour) extension.

To work on gridfoam itself, follow the
[development setup](docs/source/contributor_guide/development_setup.rst) and
read the [architecture overview](docs/source/contributor_guide/architecture/index.rst).
With the documentation dependencies installed, run `make document` and open
`docs/build/index.html` to browse the documentation locally.
