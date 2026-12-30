"""Plot saved drag experiments. Use a view name to select an optional plot."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .cases import DEFAULT_MESH, MESHES, OUTPUTS, RUNS, SOLVERS, parameters
from .plotting import diagnostics, drag, slices


def load_runs(
    root: Path,
    mesh: str | None = DEFAULT_MESH,
    cases: list[str] | None = None,
    re: list[float] | None = None,
) -> list[dict]:
    """Select completed runs and verify conditions before pairing fields."""
    folder = root / RUNS
    rows = []
    conditions = {}
    spacing_by_shape = {}
    for path in sorted(folder.glob("*/*/*/re_*/summary.json")):
        level_name, name, solver, label, _ = path.relative_to(folder).parts
        if mesh is not None and level_name != mesh:
            continue
        if cases is not None and name not in cases:
            continue
        if re is not None and float(label[3:]) not in re:
            continue
        row = json.loads(path.read_text())
        ctx = row.pop("context")
        level = ctx.pop("level")
        if (
            (level_name, name, solver)
            != (row["mesh"], row["shape"], row["solver"])
            or label != f"re_{row['re']:g}"
            or solver not in SOLVERS
            or level != MESHES.get(level_name)
            or "study" in row
        ):
            raise ValueError(f"Incompatible mesh or run label at {path}")
        key = (name, row["re"])
        signature = (row.pop("geometry"), ctx)
        if conditions.setdefault(key, signature) != signature:
            raise ValueError(f"Incompatible inputs for {key} at {path}")
        if solver == "gridfoam":
            width = row.setdefault("n_cells_between_levels", 0)
            if spacing_by_shape.setdefault(name, width) != width:
                raise ValueError(
                    f"Inconsistent Fluxel spacing for {name} at {path}"
                )
        else:
            row["n_cells_between_levels"] = None
        row["D_over_h"] = 2 ** (level + 1)
        row["path"] = path.parent
        rows.append(row)
    if not rows:
        location = folder / mesh if mesh else folder
        raise FileNotFoundError(
            f"No completed runs for this selection in {location}"
        )
    return sorted(
        rows, key=lambda r: (r["shape"], r["re"], r["D_over_h"], r["solver"])
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "view",
        nargs="?",
        default="drag",
        choices=("drag", "slices", "diagnostics", "all", "grid"),
        help=(
            "Default: drag. Use all for drag, diagnostics and slices on one "
            "mesh. Use grid for a separate comparison across meshes."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUTS,
        help="Same root as the run command.",
    )
    parser.add_argument(
        "--mesh", choices=MESHES, help="Default: medium. Grid uses all levels."
    )
    parser.add_argument(
        "--cases", choices=[c.name for c in parameters().case], nargs="+"
    )
    parser.add_argument(
        "--re",
        type=float,
        nargs="+",
        help="Default: all saved Reynolds numbers.",
    )
    fields = parser.add_argument_group("slices and all")
    fields.add_argument(
        "--plane",
        choices=("xy", "xz"),
        nargs="+",
        help="Default: xy for slices, both planes for all.",
    )
    fields.add_argument(
        "--show-edges", action="store_true", help="Overlay each solver's mesh."
    )
    fields.add_argument(
        "--full-domain", action="store_true", help="Show the entire domain."
    )
    fields.add_argument(
        "--save-slices",
        action="store_true",
        help="Also save the cut meshes as VTP.",
    )
    args = parser.parse_args(argv)
    if args.view == "grid" and args.mesh:
        parser.error("grid compares all saved levels. Omit --mesh.")
    if args.view not in ("slices", "all") and (
        args.plane or args.show_edges or args.full_domain or args.save_slices
    ):
        parser.error("Use slices or all for field options.")
    return args


def _case_plots(
    folder: Path, runs: list[dict], args: argparse.Namespace
) -> None:
    groups = defaultdict(dict)
    for row in runs:
        groups[row["shape"], row["re"]][row["solver"]] = row
    planes = args.plane or (["xy", "xz"] if args.view == "all" else ["xy"])
    paired = False
    for (name, re), group in groups.items():
        if args.view in ("diagnostics", "all"):
            diagnostics.plot(folder / "diagnostics", group)
        if args.view == "diagnostics":
            continue
        if len(group) != len(SOLVERS):
            print(f"Skipping slices for {name} Re {re:g}: need both solvers")
            continue
        paired = True
        slices.plot(
            folder / "slices",
            group,
            planes,
            show_edges=args.show_edges,
            full_domain=args.full_domain,
            save_slices=args.save_slices,
        )
    if args.view == "slices" and not paired:
        raise ValueError("No matching gridfoam and OpenFOAM runs for slices")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    mesh = None if args.view == "grid" else args.mesh or DEFAULT_MESH
    runs = load_runs(args.output, mesh, args.cases, args.re)
    folder = args.output / "plots" / (mesh or "grid")
    if args.view in ("drag", "grid", "all"):
        drag.report(folder, runs, grid=args.view == "grid")
    if args.view in ("slices", "diagnostics", "all"):
        _case_plots(folder, runs, args)
    print(
        folder / args.view if args.view in ("slices", "diagnostics") else folder
    )


if __name__ == "__main__":
    main()
