"""Run matched cases in isolation, leaving all example directories intact."""

import argparse
import gc
import re
import shutil
import subprocess
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import yaml

from gridfoam.meta.config import GridfoamConfig
from gridfoam.runner import Runner

from .cases import EXAMPLES, SOLVERS, Case, mesh_status, selected, selection


def settings(case: Case, target: Path, device: str) -> dict:
    data = yaml.safe_load(
        (EXAMPLES / case.name / "gridfoam/case.yaml").read_text()
    )
    if case.n_cells_between_levels is not None:
        data["fluxel"]["n_cells_between_levels"] = case.n_cells_between_levels
    sim = data["simulator"]
    sim["device"] = device
    control = sim["control"]
    control["output"].update(
        output_dir=str(target / "outputs"),
        base_name=case.name,
        overwrite_file=True,
    )
    schemes = sim["fvSchemes"]
    if case.name == "hagen_poiseuille":
        # icoFoam uses a fixed step. At Umax = 8 and dx = 0.5, Co = 0.8.
        control.update(deltaT=0.05, adjustTimeStep=False)
        control.pop("maxCo", None)
    if case.name.startswith("ahmed_body"):
        for key in schemes["divSchemes"]:
            if key.startswith("div(phi,"):
                schemes["divSchemes"][key] = "bounded Gauss upwind"
    return data


def replace_entry(text: str, key: str, value: object) -> str:
    text, n = re.subn(
        rf"(?m)^(\s*{re.escape(key)}\s+)[^;]+;", rf"\g<1>{value};", text
    )
    if n != 1:
        raise ValueError(f"Expected one {key} entry, found {n}")
    return text


def openfoam_inputs(case: Case, data: dict) -> dict[str, bytes]:
    source = EXAMPLES / case.name / "openfoam"
    files = {}
    for folder, dest in (
        ("system", "system"),
        ("0.orig", "0"),
        ("constant", "constant"),
    ):
        root = source / folder
        paths = root.iterdir() if folder == "constant" else root.rglob("*")
        for path in paths:
            if path.is_file():
                files[f"{dest}/{path.relative_to(root)}"] = path.read_bytes()

    sim = data["simulator"]
    control = files["system/controlDict"].decode()
    scheme = sim["fvSchemes"]["ddtSchemes"]["default"]
    if (scheme == "steadyState") != case.steady:
        raise ValueError(f"{case.name}: inconsistent time scheme")
    for key in ("endTime", "deltaT", "writeInterval", "writeControl"):
        control = replace_entry(control, key, sim["control"][key])
    if case.name == "hagen_poiseuille":
        control = replace_entry(control, "adjustTimeStep", "off")
    files["system/controlDict"] = control.encode()

    if case.external:
        mesh = Path(data["fluxel"]["mesh_path"])
        filename = (
            "motorBike.obj" if case.name.startswith("motorBike") else mesh.name
        )
        files[f"constant/triSurface/{filename}"] = mesh.read_bytes()
    if case.name.startswith("motorBike"):
        # The default boundary limit of 20 allows highly skew wall faces.
        files["system/meshQualityDict"] += b"\nmaxBoundarySkewness 4;\n"
    if case.name == "cylinder":
        schemes = files["system/fvSchemes"].decode()
        files["system/fvSchemes"] = replace_entry(
            schemes, "div(phi,U)", sim["fvSchemes"]["divSchemes"]["div(phi,U)"]
        ).encode()
    if case.application == "simpleFoam":
        factors = sim["fvSolution"]["relaxationFactors"]
        equations = "".join(
            f"        {key} {value};\n"
            for key, value in factors["equations"].items()
            if key in sim["conditions"]
        )
        solution, n = re.subn(
            r"relaxationFactors\s*\{\s*equations\s*\{[^}]*\}\s*\}",
            "relaxationFactors\n{\n"
            f"    fields {{ p {factors['fields']['p']}; }}\n"
            "    equations\n    {\n" + equations + "    }\n}",
            files["system/fvSolution"].decode(),
        )
        if n != 1:
            raise ValueError(f"{case.name}: unexpected relaxation factors")
        files["system/fvSolution"] = solution.encode()
    return files


def openfoam_commands(case: Case) -> list[list[str]]:
    commands = []
    if case.application == "simpleFoam":
        commands.append(["surfaceFeatureExtract"])
    commands.append(["blockMesh"])
    if case.external:
        commands.append(["snappyHexMesh", "-overwrite"])
        if case.name.startswith("motorBike"):
            commands.append(["topoSet"])
    if case.name == "cavity_with_baffle":
        commands.extend([["topoSet"], ["createBaffles", "-overwrite"]])
    commands.append(["checkMesh"])
    if case.external:
        commands.append(["potentialFoam", "-writephi"])
    commands.append([case.application])
    commands.append(
        ["foamToVTK", "-latestTime"]
        if case.steady
        else ["foamToVTK", "-noZero"]
    )
    return commands


@contextmanager
def fresh_run(target: Path) -> Generator[None, None, None]:
    """Keep the last run recoverable until its replacement succeeds."""
    if target.resolve() != target.absolute():
        raise ValueError(
            f"Refusing to replace a linked run directory: {target}"
        )
    if not target.exists():
        yield
        return
    if not target.is_dir():
        raise NotADirectoryError(target)

    # Run at the final path so gridfoam's case.yaml and OpenFOAM's VTK
    # series refer to the correct directory.
    backup = Path(
        tempfile.mkdtemp(dir=target.parent, prefix=f".{target.name}-")
    )
    previous = target.rename(backup / "previous")
    try:
        yield
    except BaseException as exc:
        if target.exists():
            failed = target.rename(backup / target.name)
            exc.add_note(f"Failed run saved at {failed}")
        previous.rename(target)
        raise
    else:
        shutil.rmtree(backup)


def run(
    case: Case, solver: str, target: Path, device: str, dry_run: bool
) -> None:
    data = settings(case, target.parent / "gridfoam", device)
    runner = None
    if solver == "gridfoam":
        files = {"case.yaml": yaml.safe_dump(data, sort_keys=False).encode()}
        runner = Runner.from_config(GridfoamConfig.model_validate(data))
        mesh = data["fluxel"].get("mesh_path")
        if mesh and not Path(mesh).is_file():
            raise FileNotFoundError(mesh)
    else:
        files = openfoam_inputs(case, data)
    control = data["simulator"]["control"]
    spacing = (
        f" n_cells_between_levels={case.n_cells_between_levels}"
        if solver == "gridfoam" and case.n_cells_between_levels is not None
        else ""
    )
    action = "Replace" if target.exists() else "Run"
    print(
        f"{action} {case.name} {solver}: end={control['endTime']}"
        f" dt={control['deltaT']}{spacing} -> {target}",
        flush=True,
    )
    if dry_run:
        return
    with fresh_run(target):
        for name, content in files.items():
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        if runner is not None:
            runner.run()
        else:
            for command in openfoam_commands(case):
                with (target / f"log.{command[0]}").open("w") as log:
                    subprocess.run(
                        command,
                        cwd=target,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                if (
                    command[0] == "checkMesh"
                    and mesh_status(target) != "passed"
                ):
                    raise RuntimeError(
                        f"Check mesh quality in {target}/log.checkMesh"
                    )
        (target / "completed").touch()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection(parser)
    parser.add_argument(
        "--solver",
        choices=(*SOLVERS, "all"),
        help="Override the YAML solver switches for the selected cases.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for case in selected(args):
        for solver in SOLVERS:
            if args.solver is None and not getattr(case, solver):
                print(
                    f"Skip {case.name} {solver} (disabled in {args.parameters})"
                )
                continue
            if args.solver not in (None, "all", solver):
                continue
            run(
                case,
                solver,
                args.output.resolve() / "runs" / case.name / solver,
                args.device,
                args.dry_run,
            )
            gc.collect()


if __name__ == "__main__":
    main()
