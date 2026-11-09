"""Patch selectors for boundary conditions and related lookups."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Annotated, assert_never

from pydantic import PlainSerializer, PlainValidator

from gridfoam.meta.enums import DomainBoundaryPatch

DOMAIN_PREFIX = "domain:"
"""Prefix of a background-box face token, such as ``domain:xMinus``."""

REGEX_PREFIX = "re:"
"""Prefix of a regular expression over mesh patch labels."""

type PatchName = str | DomainBoundaryPatch
"""Mesh label or expanded domain-face token."""

type PatchSelector = str | RegexPatch | DomainBoundaryPatch
"""One classified entry: exact label, ``re:`` pattern, or domain face."""


@dataclass(frozen=True, slots=True)
class RegexPatch:
    """``re.fullmatch`` pattern; ``pattern`` omits the ``re:`` prefix."""

    pattern: str

    def __post_init__(self) -> None:
        """Reject empty or invalid regular expressions."""
        if self.pattern == "":
            raise ValueError("patch regex after 're:' is empty")
        try:
            re.compile(self.pattern)
        except re.error as exc:
            raise ValueError(
                f"invalid patch regex {self.pattern!r}: {exc}"
            ) from exc

    def __str__(self) -> str:
        """Return the ``re:`` pattern as written in a patch selector."""
        return f"{REGEX_PREFIX}{self.pattern}"

    def match_labels(self, mesh_labels: Iterable[str]) -> list[str]:
        """Return mesh labels fully matched by this pattern.

        Parameters
        ----------
        mesh_labels : iterable of str
            Mesh patch labels tested with ``re.fullmatch``.

        Returns
        -------
        list of str
            Labels that fully match ``pattern``.

        Raises
        ------
        ValueError
            When nothing matches.
        """
        compiled = re.compile(self.pattern)
        matched = [label for label in mesh_labels if compiled.fullmatch(label)]
        if not matched:
            raise ValueError(
                f"patch pattern {self.pattern!r} matched no mesh patches"
            )
        return matched


def _parse_domain_patch(text: str) -> DomainBoundaryPatch:
    try:
        return DomainBoundaryPatch(text)
    except ValueError as exc:
        known = ", ".join(patch.value for patch in DomainBoundaryPatch)
        raise ValueError(
            f"unknown domain boundary {text!r}; expected one of {known}"
        ) from exc


def parse_patch_text(entry: object) -> PatchSelector:
    """Classify a label, ``re:`` pattern, or ``domain:`` face entry.

    Parameters
    ----------
    entry : object
        Label, ``re:`` pattern, ``domain:`` face, or a classified
        selector.

    Returns
    -------
    PatchSelector
        Exact label, ``RegexPatch``, or domain face.

    Raises
    ------
    ValueError
        ``entry`` is empty, not a string, or an invalid pattern or
        domain face.
    """
    if isinstance(entry, RegexPatch | DomainBoundaryPatch):
        return entry
    if not isinstance(entry, str):
        raise ValueError(
            f"patch entry must be a string, got {type(entry).__name__}"
        )
    if entry == "":
        raise ValueError("patch entry is empty")
    if entry.startswith(DOMAIN_PREFIX):
        return _parse_domain_patch(entry)
    if entry.startswith(REGEX_PREFIX):
        return RegexPatch(entry.removeprefix(REGEX_PREFIX))
    return entry


PatchEntry = Annotated[
    PatchSelector,
    PlainValidator(parse_patch_text),
    PlainSerializer(str, return_type=str, when_used="json"),
]
"""Boundary patch entry validated as label, regex, or domain face."""


def require_mesh_patch_label(label: str) -> str:
    """Return a mesh label that does not use ``domain:`` or ``re:``.

    Parameters
    ----------
    label : str
        Candidate mesh patch label.

    Returns
    -------
    str
        ``label`` when it has no reserved prefix.

    Raises
    ------
    ValueError
        ``label`` is empty or starts with ``domain:`` or ``re:``.
    """
    if label == "":
        raise ValueError("mesh patch label is empty")
    if label.startswith((DOMAIN_PREFIX, REGEX_PREFIX)):
        raise ValueError(
            f"mesh patch label {label!r} uses a reserved prefix "
            "('domain:' or 're:')"
        )
    return label


def _collect_mesh_labels(mesh_patches: Iterable[PatchName]) -> list[str]:
    """List mesh labels from ``mesh_patches``, omitting domain faces."""
    labels: list[str] = []
    for patch in mesh_patches:
        if isinstance(patch, DomainBoundaryPatch):
            continue
        if not isinstance(patch, str):
            raise ValueError(
                f"mesh patch label must be a str, got {type(patch).__name__}"
            )
        labels.append(require_mesh_patch_label(patch))
    return labels


def _expand_entry(
    entry: PatchSelector,
    mesh_label_set: set[str],
) -> list[PatchName]:
    """Patch names selected by one entry, in mesh order for a regex."""
    parsed = parse_patch_text(entry)
    match parsed:
        case DomainBoundaryPatch():
            return [parsed]
        case RegexPatch():
            return parsed.match_labels(mesh_label_set)
        case str():
            if parsed not in mesh_label_set:
                raise ValueError(f"patch {parsed!r} is not on the mesh")
            return [parsed]
        case _:
            assert_never(parsed)


def expand_patch_names(
    entries: Iterable[PatchSelector],
    mesh_patches: Iterable[PatchName],
) -> list[PatchName]:
    """Resolve entries to mesh labels and domain faces, deduplicated.

    Parameters
    ----------
    entries : iterable of PatchSelector
        Labels, patterns, and domain faces to resolve.
    mesh_patches : iterable of PatchName
        Mesh labels and domain faces present on the mesh.

    Returns
    -------
    list of PatchName
        Resolved names, without duplicates.
    """
    mesh_labels = _collect_mesh_labels(mesh_patches)
    mesh_label_set = set(mesh_labels)
    selected: list[PatchName] = []
    seen: set[str] = set()
    for entry in entries:
        for patch in _expand_entry(entry, mesh_label_set):
            identity = str(patch)
            if identity in seen:
                continue
            seen.add(identity)
            selected.append(patch)
    return selected


def is_name_pattern(solver_key: str) -> bool:
    """Whether an ``fvSolution`` solver key is a regular expression.

    A key is a pattern when it contains ``(``, ``)``, ``*``, or ``|``.

    Parameters
    ----------
    solver_key : str
        Solver dictionary key.

    Returns
    -------
    bool
        True when the key contains ``(``, ``)``, ``*``, or ``|``.
    """
    return any(mark in solver_key for mark in "()*|")
