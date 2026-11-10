.. _contributor-configuration:

Adding configuration options
============================

Pydantic models under ``src/gridfoam/meta/config/`` validate simulation YAML.
``meta/enums.py`` defines serialized choices. Runtime code consumes these
validated objects rather than repeatedly interpreting raw dictionaries.

Add an option
-------------

#. Add the field to the model that owns the setting, with an explicit type.
#. Provide a default when the option is backward compatible.
#. Add a validator for constraints that the type cannot express.
#. Connect the validated value to its implementation.
#. Update a representative case and the user guide.
#. Test valid, default, and invalid inputs.

Configuration models are generally frozen. Keep evolving simulation state in
fields, algorithms, or model state objects instead of mutating configuration.

Add a selectable implementation
-------------------------------

A named implementation also needs a serialized enum value, a configuration
variant when it has distinct parameters, and a factory or parser branch.
Test both parsing and selection: accepting a value does not establish that
the runner uses it.

Keep serialized values stable. Changing an enum's string value changes the
accepted YAML, even if the Python member name stays the same. Use aliases
consistently for OpenFOAM-style YAML keys.

Schemes and field names
-----------------------

``meta/config/scheme_lines.py`` parses scheme lines into typed selections.
``FvSchemesConfig`` retains them; ``FvDiscretization`` looks them up by term
name. Comma whitespace in keys is normalized during configuration loading.

``runner/fields.py`` constructs initial fields and their boundary conditions.
Use the helpers in ``meta/field_names.py`` for field identifiers, and keep
solver keys, scheme keys, and field names consistent.

Configuration parsing tests live under ``tests/unit/meta/``. Use an
integration test with a complete case when the change connects several
configuration sections or affects case preparation.
