{% macro bookmaker_margin(odds_columns) -%}
    ({% for column in odds_columns %}1.0 / {{ column }}{% if not loop.last %} + {% endif %}{% endfor %} - 1.0)
{%- endmacro %}


{% macro implied_probability(odds_column, odds_columns) -%}
    ((1.0 / {{ odds_column }}) / ({% for column in odds_columns %}1.0 / {{ column }}{% if not loop.last %} + {% endif %}{% endfor %}))
{%- endmacro %}
