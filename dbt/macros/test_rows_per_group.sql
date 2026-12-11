{% test rows_per_group(model, group_by, expected) %}

    select
        {{ group_by }} as group_value,
        count(*) as row_count
    from {{ model }}
    group by {{ group_by }}
    having count(*) != {{ expected }}

{% endtest %}
