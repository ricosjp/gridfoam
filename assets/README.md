# Starter cases

These YAML files provide starting points for common simulations. Copy a case,
adjust its mesh and boundary conditions, and choose an output directory. The
files can be loaded directly; no template rendering is required.

| Directory | Cases |
| --- | --- |
| `laminar/` | Steady SIMPLE and transient PISO or PIMPLE flow |
| `heat/` | Pure conduction, a heated cavity, and a heat-transfer-coefficient wall |
| `ras/` | Reynolds-averaged turbulence with k–epsilon, k–omega SST or Spalart–Allmaras |

For example, from the repository root:

```sh
cp assets/laminar/piso.yaml my-case.yaml
```

Edit `my-case.yaml` before running. Set `simulator.device` to `cpu` or `cuda`
to match your PyTorch installation, and set
`simulator.control.output.output_dir` to the directory for your results.

```sh
uv run python -m gridfoam.runner my-case.yaml
```

Heat-transfer cases require both `simulator.properties.boussinesq` and a
temperature field named `T`. Adding `T` alone does not enable heat transport.
The conduction starter uses `beta: 0` to disable buoyancy.

See the [configuration guide](../docs/source/user_guide/configuration.rst) for
the YAML structure, [`examples/`](../examples/) for complete simulations with
OpenFOAM companions, and [`verifications/`](../verifications/) and [`validations/`](../validations/) for numerical checks.
