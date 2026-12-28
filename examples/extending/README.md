# Extending gridfoam

Each directory here plugs one piece of user code into gridfoam through a
public interface. Read them with the layer map below: an extension only
depends on the layers beneath the one it plugs into, and it is handed to
gridfoam by a layer above.

```
runner      Simulation / Runner / ISnapshotWriter / IPhysicsModule
  adjoint | post   IRegion (region statistics)
algorithm   IFlowAlgorithm / ICoupledStage / coupling_iteration
physics     ITurbulenceModel / IEddyViscosity
equation    IEquation / WeightedEquation / TimeLevel
linalg      ILinearSolver / IPreconditioner / ISolverProvider
fv | boundary | io   operators and schemes / boundary conditions
core        CellField / FaceField / Grid
```

| Example | Interface | Layer | Handed over by |
| --- | --- | --- | --- |
| [custom_equation](custom_equation) | `IEquation` | equation | `WeightedEquation(eq).matrix(field)`, solved by `make_solver(config)` |
| [boundary_condition](boundary_condition) | `LocalBoundaryCondition` | boundary | `Runner.prepare(boundary_conditions={U: {patch: bc}})` |
| [fv_scheme](fv_scheme) | `IGradOperator` via `IOperatorFactory` | fv | `Runner.prepare(scheme=FvDiscretization(..., operators=...))` |
| [linear_solver](linear_solver) | `IPreconditioner` / `IPreconditionerFactory` | linalg | `make_solver(config, preconditioner_factory=...)` in `Runner.prepare(solution=...)` |
| [turbulence_model](turbulence_model) | `IEddyViscosity` | physics | `algorithm.with_turbulence(model)` in `Runner.prepare(algorithm_factory=...)` |
| [flow_algorithm](flow_algorithm) | `IFlowAlgorithm` | algorithm | `Runner.prepare(algorithm_factory=...)` |
| [physics_module](physics_module) | `IPhysicsModule` + `ICoupledStage` + `IEquation` | runner / algorithm | `Runner.prepare(modules=(...,))` |
| [region](region) | `IRegion` | post | `Runner.from_config(config, regions={name: region})`, named in `regionStatistics` |
| [snapshot_writer](snapshot_writer) | `ISnapshotWriter` | runner | `Runner.from_config(config, writer=...)` |

`Runner.prepare` plugs code in before the models and flow algorithm are
assembled:

```python
case = runner.prepare(
    scheme=...,  # IDiscretization
    solution=...,  # ISolverProvider
    modules=(...,),  # IPhysicsModule, after the configured ones
    algorithm_factory=...,  # Simulation -> IFlowAlgorithm
    boundary_conditions={...},  # field -> patch -> BoundaryCondition
)
```

The algorithm factory and the boundary conditions are applied again after
`Simulation.remesh`, so they survive a change of grid. A condition or
algorithm assigned to the case directly does not.

Each `run.py` starts with a docstring naming the interface, where it plugs
in and what the example computes. `run(output_dir, ...)` runs a small case
and returns a summary; the tests in `tests/integration/examples/` call it.
Run a larger case with

```bash
uv run python -m examples.extending.<name>.run
```

## How state flows through a step

The runner passes values, not mutable objects, from one stage to the next:

1. `Simulation.state` is a frozen `SimulationState` (fields, fluxes, turbulence
   state, Crank-Nicolson `TimeHistory`). To change a field from a script,
   assign a new one:
   `case.state = case.state.with_fields({...}).with_initial_flow(case.pressure_name)`.
2. `Simulation.step` archives old time levels, solves the user scalar
   equations of each stage, and calls `IFlowAlgorithm.step` with a
   `CouplingState`. The algorithm runs its `ICoupledStage`s (momentum,
   pressure, turbulence, heat and those of physics modules); each stage
   reads a state and returns a new one in a `StageResult`.
3. The step ends as a read-only `StepResult` handed to observers and
   `ISnapshotWriter`s.

Equations never store state: `IEquation.assemble(field, time)` reads the
step width and histories from a `TimeLevel` and calls `time.ddt(...)`.
