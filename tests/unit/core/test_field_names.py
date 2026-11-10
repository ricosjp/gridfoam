"""Reserved flow labels and divergence names are built without a parser."""

from __future__ import annotations

from gridfoam.meta.field_names import (
    FLOW_UNKNOWNS,
    PHI,
    PRESSURE,
    VELOCITY,
    div_field_name,
    field_name,
)


def test_reserved_flow_labels() -> None:
    """Velocity, pressure, and flux keep the OpenFOAM labels."""
    assert VELOCITY == "U"
    assert PRESSURE == "p"
    assert PHI == "phi"
    assert {VELOCITY, PRESSURE, PHI} <= FLOW_UNKNOWNS


def test_field_name_wraps_a_label() -> None:
    """``field_name`` returns the label unchanged as a ``FieldName``."""
    assert field_name("U") == VELOCITY
    assert field_name("k") == "k"
    assert field_name("T") == "T"


def test_div_field_name_uses_phi_by_default() -> None:
    """A stored divergence is labelled ``div(flux, field)``."""
    assert div_field_name(VELOCITY) == "div(phi, U)"
    assert div_field_name(PRESSURE, PHI) == "div(phi, p)"
    assert div_field_name(field_name("k"), field_name("phi")) == "div(phi, k)"
