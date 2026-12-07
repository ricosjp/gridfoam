"""``python -m gridfoam.runner case.yaml``."""

import argparse
import logging
from pathlib import Path

from gridfoam.runner.runner import Runner


def main() -> None:
    """Run a YAML case using command-line configuration and output options."""
    parser = argparse.ArgumentParser(description="Run a Gridfoam YAML case")
    parser.add_argument("case", type=Path, help="path to the case YAML")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    Runner.from_config(args.case).run()


if __name__ == "__main__":
    main()
