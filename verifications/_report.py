"""Publish the measurements behind each figure as a Sphinx CSV table."""

import csv
from collections.abc import Iterable, Sequence
from pathlib import Path


def write_table(
    figure: Path, columns: Sequence[str], rows: Iterable[Sequence[object]]
) -> None:
    """Write the table beside the figure, preserving the order of its series."""
    path = figure.with_suffix(".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)
