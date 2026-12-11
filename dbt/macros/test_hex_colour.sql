{% test hex_colour(model, column_name) %}

    select {{ column_name }} as invalid_colour
    from {{ model }}
    where
        {{ column_name }} is not null
        and not regexp_full_match({{ column_name }}, '#[0-9a-f]{6}')

{% endtest %}
