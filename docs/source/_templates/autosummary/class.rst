{{ fullname }}
{{ underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}

{% set fields = attributes | reject("in", inherited_members) | list %}
{% if fields %}
{% set descriptions = field_descriptions[fullname] %}
.. rubric:: Attributes

{% for item in fields %}
.. autoattribute:: {{ objname }}.{{ item }}

{% if item in descriptions %}
{{ descriptions[item] | indent(3, true) }}
{% endif %}

{% endfor %}
{% endif %}
{% set operations = methods | reject("in", inherited_members) | reject("equalto", "__init__") | list %}
{% if operations %}
.. rubric:: Methods

.. autosummary::
   :toctree: .
   :template: autosummary/method.rst

{% for item in operations %}
   ~{{ objname }}.{{ item }}
{%- endfor %}
{% endif %}
