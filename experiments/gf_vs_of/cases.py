"""Read the shared run and plot settings from parameters.yml."""

import argparse
import re
from functools import cached_property
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, PositiveFloat, StrictBool

ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT.parents[1] / "examples"
OUTPUTS = ROOT / "outputs"
PARAMETERS = ROOT / "parameters.yml"
SOLVERS = ("gridfoam", "openfoam")
Quantity = Literal["U", "p", "p_rgh", "T", "k", "omega", "nut"]


class Case(BaseModel, frozen=True, extra="forbid", allow_inf_nan=False):
    name: str = Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
    slice_modes: tuple[Literal["xy", "xz", "yz"], ...] = Field(min_length=1)
    slice_origin: tuple[float, float, float]
    openfoam: StrictBool
    gridfoam: StrictBool
    fields: tuple[Quantity, ...] = Field(default=("U", "p"), min_length=1)
    closed: StrictBool = False
    window: tuple[float, float, float, float] | None = None
    height: PositiveFloat | None = None
    n_cells_between_levels: int | None = Field(default=None, ge=0, strict=True)

    @cached_property
    def application(self) -> str:
        """Use the solver already specified in the example."""
        path = EXAMPLES / self.name / "openfoam/system/controlDict"
        match = re.search(r"(?m)^\s*application\s+(\w+)\s*;", path.read_text())
        if not match or match[1] not in (
            "icoFoam",
            "pimpleFoam",
            "simpleFoam",
            "laplacianFoam",
            "buoyantBoussinesqSimpleFoam",
        ):
            raise ValueError(f"Unsupported application in {path}")
        return match[1]

    @property
    def steady(self) -> bool:
        return self.application not in ("icoFoam", "pimpleFoam")

    @property
    def external(self) -> bool:
        return self.application in ("simpleFoam", "pimpleFoam")


class Parameters(BaseModel, extra="forbid"):
    case: list[Case] = Field(min_length=1)


def load_cases(path: Path = PARAMETERS) -> list[Case]:
    cases = Parameters.model_validate(yaml.safe_load(path.read_text())).case
    if len({case.name for case in cases}) != len(cases):
        raise ValueError(f"Duplicate case name in {path}")
    return cases


def selection(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--parameters", type=Path, default=PARAMETERS)
    parser.add_argument("--cases", nargs="+", metavar="NAME")
    parser.add_argument("--exclude", nargs="+", metavar="NAME", default=[])
    parser.add_argument("--output", type=Path, default=OUTPUTS)


def selected(args: argparse.Namespace) -> list[Case]:
    try:
        cases = load_cases(args.parameters)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise SystemExit(f"{args.parameters}: {exc}") from exc
    known = {case.name for case in cases}
    names = set(args.cases or known)
    if unknown := (names | set(args.exclude)) - known:
        raise SystemExit(
            f"Unknown case(s) in {args.parameters}: {sorted(unknown)}"
        )
    names -= set(args.exclude)
    if not names:
        raise SystemExit("No cases selected")
    return [case for case in cases if case.name in names]


def mesh_status(folder: Path) -> str:
    """checkMesh can exit successfully even when a mesh check failed."""
    log = folder / "log.checkMesh"
    if log.is_file():
        text = log.read_text()
        if "mesh checks." in text and "Failed " in text:
            return "failed"
        if "Mesh OK." in text:
            return "passed"
    return "unknown"
