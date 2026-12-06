"""Patch selectors: labels, ``re:`` patterns and ``domain:`` faces."""

from __future__ import annotations

import pytest

from gridfoam.meta.config.patch_name import (
    RegexPatch,
    expand_patch_names,
    is_name_pattern,
    parse_patch_text,
    require_mesh_patch_label,
)
from gridfoam.meta.enums import DomainBoundaryPatch

_MESH = ["inlet", "wall_1", "wall_2", "outlet"]


class TestErrorHandling:
    """Empty, invalid and unmatched patch selectors."""

    @pytest.mark.parametrize(
        ("entry", "match"),
        [
            ("", "empty"),
            (1, "must be a string"),
            ("re:", "empty"),
            ("re:[", "invalid patch regex"),
            ("domain:nope", "unknown domain boundary"),
        ],
    )
    def test_rejects_invalid_patch_text(
        self, entry: object, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            parse_patch_text(entry)

    @pytest.mark.parametrize(
        ("label", "match"),
        [
            ("", "empty"),
            ("domain:xMinus", "reserved prefix"),
            ("re:wall", "reserved prefix"),
        ],
    )
    def test_rejects_empty_or_reserved_mesh_label(
        self, label: str, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            require_mesh_patch_label(label)

    def test_regex_matching_nothing_raises(self) -> None:
        with pytest.raises(ValueError, match="matched no mesh patches"):
            RegexPatch("nope").match_labels(_MESH)

    def test_rejects_label_not_on_the_mesh(self) -> None:
        with pytest.raises(ValueError, match="not on the mesh"):
            expand_patch_names(["missing"], _MESH)

    def test_rejects_reserved_prefix_in_mesh_list(self) -> None:
        with pytest.raises(ValueError, match="reserved prefix"):
            expand_patch_names([], ["re:wall"])

    @pytest.mark.untyped_input
    def test_rejects_mesh_entry_of_other_type(self) -> None:
        with pytest.raises(ValueError, match="must be a str"):
            expand_patch_names([], [1])  # pyrefly: ignore [bad-argument-type]


class TestNumerics:
    """Classified selectors and deduplicated expansion."""

    def test_text_is_classified_as_label_regex_or_domain_face(self) -> None:
        assert parse_patch_text("inlet") == "inlet"
        regex = parse_patch_text("re:wall_.*")
        assert isinstance(regex, RegexPatch)
        assert regex.pattern == "wall_.*"
        assert str(regex) == "re:wall_.*"
        assert parse_patch_text("domain:xMinus") is DomainBoundaryPatch.X_MINUS

    def test_classified_values_are_returned_unchanged(self) -> None:
        regex = RegexPatch("wall_.*")
        assert parse_patch_text(regex) is regex
        face = DomainBoundaryPatch.Y_PLUS
        assert parse_patch_text(face) is face

    def test_plain_mesh_label_is_accepted(self) -> None:
        assert require_mesh_patch_label("inlet") == "inlet"

    def test_regex_matches_in_mesh_order(self) -> None:
        assert RegexPatch("wall_.*").match_labels(_MESH) == ["wall_1", "wall_2"]

    def test_expand_deduplicates_in_entry_order(self) -> None:
        """A later exact label does not repeat a regex hit.

        Regex hits keep the mesh-label set order, which is not the
        list order passed to ``expand_patch_names``.
        """
        selected = expand_patch_names(
            ["re:wall_.*", "inlet", "wall_1", DomainBoundaryPatch.X_MINUS],
            [*_MESH, DomainBoundaryPatch.Y_PLUS],
        )
        assert set(selected[:2]) == {"wall_1", "wall_2"}
        assert selected[2:] == ["inlet", DomainBoundaryPatch.X_MINUS]
        assert selected.count("wall_1") == 1

    def test_domain_face_need_not_be_listed_on_the_mesh(self) -> None:
        selected = expand_patch_names(
            [DomainBoundaryPatch.Y_PLUS, "inlet"],
            [DomainBoundaryPatch.X_MINUS, "inlet"],
        )
        assert selected == [DomainBoundaryPatch.Y_PLUS, "inlet"]

    @pytest.mark.parametrize(
        ("key", "pattern"),
        [
            ("U", False),
            ("pFinal", False),
            ("U.*", True),
            ("(p|U)", True),
            ("p|U", True),
            ("p)", True),
        ],
    )
    def test_regex_metacharacters_mark_a_name_pattern(
        self, key: str, pattern: bool
    ) -> None:
        assert is_name_pattern(key) is pattern
