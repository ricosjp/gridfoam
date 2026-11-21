"""``python -m gridfoam.io case.yaml`` converts saved samples to VTK."""

import argparse
import logging
from pathlib import Path

from gridfoam.io.vtk import export_snapshots
from gridfoam.meta.config.case import load_config


def main() -> None:
    """Export stored field snapshots to VTK using command-line options."""
    parser = argparse.ArgumentParser(
        description="Convert Gridfoam snapshots to VTK"
    )
    parser.add_argument(
        "case", type=Path, help="YAML identifying the output directory"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=None,
        help="replace existing VTK files",
    )
    parser.add_argument(
        "--shrink", type=float, default=1.0, help="face visualization scale"
    )
    parser.add_argument(
        "--offset", type=float, default=0.0, help="face visualization offset"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    export_snapshots(
        load_config(args.case).simulator.control.output,
        overwrite=args.overwrite,
        shrink=args.shrink,
        offset=args.offset,
    )


if __name__ == "__main__":
    main()
