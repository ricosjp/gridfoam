"""Collect per-step continuity and component-wise linear-solver reports."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from gridfoam.core.fields import FaceField
from gridfoam.linalg.performance import (
    ScalarPerformance,
    SolveRecord,
    SolverPerformance,
    component_field_names,
)
from gridfoam.meta.config import OutputConfig, PostProcessingConfig
from gridfoam.meta.field_names import FieldName, field_name
from gridfoam.post.csv_series import CsvSeries
from gridfoam.post.diagnostics.continuity import compute_continuity_error


@dataclass(frozen=True)
class ContinuityError:
    """Local, signed global and cumulative continuity errors for one step."""

    local: float
    global_error: float
    cumulative: float


def aggregate_performances(
    records: Sequence[SolveRecord],
) -> dict[FieldName, SolverPerformance]:
    """First initial residual, last final residual, and summed iterations.

    A field can be solved repeatedly by pressure and outer correctors. Its
    convergence flag is true only if every solve converged. The current
    SolverPerformance API stores that flag for the entire field, so CSV
    repeats it for all components rather than inventing component flags.

    Parameters
    ----------
    records : sequence of SolveRecord
        Linear solves for one step, possibly repeated per field.

    Returns
    -------
    dict of FieldName to SolverPerformance
        First initial residual, last final residual, and summed
        iterations for each field.

    Raises
    ------
    ValueError
        A field's component count changes between solves.
    """
    grouped: dict[FieldName, SolverPerformance] = {}
    for record in records:
        name, performance = record.name, record.performance
        previous = grouped.get(name)
        if previous is None:
            grouped[name] = performance
            continue
        if previous.n_components != performance.n_components:
            raise ValueError(f"{name}: component count changed between solves")
        grouped[name] = SolverPerformance(
            performance.solver,
            tuple(
                ScalarPerformance(
                    earlier.initial_residual,
                    later.final_residual,
                    earlier.n_iterations + later.n_iterations,
                    earlier.converged and later.converged,
                    earlier.singular or later.singular,
                )
                for earlier, later in zip(
                    previous.components,
                    performance.components,
                    strict=True,
                )
            ),
        )
    return grouped


def _solver_columns(
    config: PostProcessingConfig, field_components: Mapping[FieldName, int]
) -> dict[tuple[FieldName, int], str]:
    """Resolve field selection once for both solver reports."""
    if config.solver_info is None:
        return {}
    configured = config.solver_info.fields
    selected = (
        list(field_components)
        if configured is None
        else [field_name(name) for name in configured]
    )
    columns = {}
    for name in dict.fromkeys(selected):
        if name not in field_components:
            raise ValueError(f"solverInfo: unknown field {name!r}")
        labels = component_field_names(name, field_components[name])
        for index, label in enumerate(labels):
            columns[name, index] = label
    return columns


class DiagnosticsCollector:
    """Stream continuity and solver reports at their own intervals.

    ``field_components`` fixes column names before the first step. An absent
    solve leaves empty cells, e.g. U when momentumPredictor is disabled.
    The last normal step or a converged SIMPLE step is always written.
    """

    def __init__(
        self,
        config: PostProcessingConfig,
        output: OutputConfig,
        field_components: Mapping[FieldName, int],
    ) -> None:
        self.config = config
        self.cumulative = 0.0
        self.last_continuity: ContinuityError | None = None
        self._last_step = 0
        self._columns = _solver_columns(config, field_components)
        suffixes = ("solver", "initial", "final", "iters", "converged")
        header = ["time"]
        header.extend(
            f"{label}_{suffix}"
            for label in self._columns.values()
            for suffix in suffixes
        )
        self._continuity = (
            None
            if config.continuity_error is None
            else CsvSeries(
                output.output_dir / "continuity_error.csv",
                ["time", "local", "global", "cumulative"],
                overwrite=output.overwrite_file,
            )
        )
        self._solvers = (
            None
            if config.solver_info is None
            else CsvSeries(
                output.output_dir / "solver_info.csv",
                header,
                overwrite=output.overwrite_file,
            )
        )
        self._regional = None
        if (
            config.solver_info is not None
            and config.solver_info.region_residuals
        ):
            self._regional = CsvSeries(
                output.output_dir / "region_residuals.csv",
                [
                    "step",
                    "time",
                    "grid_id",
                    "solve_id",
                    "field",
                    "region_id",
                    "initial",
                    "final",
                    "converged",
                ],
                overwrite=output.overwrite_file,
            )

    def record_step(
        self,
        step: int,
        *,
        time: float,
        delta_t: float,
        phi: FaceField | None,
        records: Sequence[SolveRecord],
        grid_id: int = 0,
        final: bool = False,
    ) -> None:
        """Accumulate every step using actual simulation time and delta_t.

        Parameters
        ----------
        step : int
            Step index, strictly greater than the previous step.
        time : float
            Simulation time written to the CSV rows.
        delta_t : float
            Time step used by the continuity error.
        phi : FaceField or None
            Volumetric flux, required when continuity errors are
            configured.
        records : sequence of SolveRecord
            Linear solves recorded for this step.
        grid_id : int, optional
            Identifier of the mesh on which these solves ran.
        final : bool, optional
            Write this step even when it is off the CSV interval.

        Raises
        ------
        ValueError
            ``step`` does not increase, continuity is configured without
            ``phi``, or a solver component count changes.
        """
        if step <= self._last_step:
            raise ValueError("diagnostic steps must increase strictly")
        self._last_step = step
        continuity = self.config.continuity_error
        if continuity is not None:
            error = self._accumulate_continuity(phi, delta_t)
            if final or step % continuity.write_interval == 0:
                assert self._continuity is not None
                self._continuity.append(
                    [time, error.local, error.global_error, error.cumulative]
                )
        solvers = self.config.solver_info
        if solvers is not None and (
            final or step % solvers.write_interval == 0
        ):
            assert self._solvers is not None
            self._solvers.append(self._solver_row(time, records))
            if self._regional is not None:
                self._regional.extend(
                    self._region_rows(step, time, grid_id, records)
                )

    def _accumulate_continuity(
        self, phi: FaceField | None, delta_t: float
    ) -> ContinuityError:
        """Include steps between writes in the running continuity error."""
        if phi is None:
            raise ValueError("continuityError requires a flow flux")
        local, global_error = compute_continuity_error(phi, delta_t)
        self.cumulative += global_error
        self.last_continuity = ContinuityError(
            local, global_error, self.cumulative
        )
        return self.last_continuity

    def _region_rows(
        self,
        step: int,
        time: float,
        grid_id: int,
        records: Sequence[SolveRecord],
    ) -> Iterator[tuple[object, ...]]:
        """Preserve solve indices across field filtering and correctors."""
        for solve_id, record in enumerate(records):
            for index, component in enumerate(record.performance.components):
                label = self._columns.get((record.name, index))
                if label is None:
                    continue
                for region in component.regions:
                    yield (
                        step,
                        time,
                        grid_id,
                        solve_id,
                        label,
                        region.region_id,
                        region.initial_residual,
                        region.final_residual,
                        int(region.converged),
                    )

    def _solver_row(
        self, time: float, records: Sequence[SolveRecord]
    ) -> list[object]:
        grouped = aggregate_performances(records)
        row: list[object] = [time]
        for name, index in self._columns:
            record = grouped.get(name)
            if record is None:
                row.extend([""] * 5)
            else:
                if index >= record.n_components:
                    raise ValueError(
                        f"solverInfo: component count changed for {name}"
                    )
                component = record.components[index]
                row.extend(
                    [
                        record.solver,
                        component.initial_residual,
                        component.final_residual,
                        component.n_iterations,
                        int(record.converged),
                    ]
                )
        return row
