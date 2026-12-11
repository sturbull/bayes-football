from typing import Any

from bayes_football.docs_check import PROJECT, Gap, find_gaps


def node(
    name: str,
    resource_type: str = "model",
    description: str = "A model.",
    columns: dict[str, str] | None = None,
    path: str = "models/x.sql",
    package: str = PROJECT,
) -> dict[str, Any]:
    return {
        "name": name,
        "resource_type": resource_type,
        "package_name": package,
        "description": description,
        "original_file_path": path,
        "columns": {column: {"description": text} for column, text in (columns or {}).items()},
    }


def manifest(
    nodes: dict[str, Any] | None = None,
    sources: dict[str, Any] | None = None,
    macros: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {"nodes": nodes or {}, "sources": sources or {}, "macros": macros or {}}


def test_fully_documented_project_has_no_gaps() -> None:
    documented = manifest(
        nodes={"model.p.a": node("a", columns={"id": "The ID."})},
        macros={
            "macro.p.m": {
                "name": "m",
                "package_name": PROJECT,
                "description": "Does a thing.",
                "arguments": [{"name": "x", "description": "The input."}],
            }
        },
    )

    assert find_gaps(documented) == []


def test_reports_blank_model_and_column_descriptions() -> None:
    gaps = find_gaps(
        manifest(nodes={"model.p.a": node("a", description=" ", columns={"id": "", "ok": "Yes."})})
    )

    assert gaps == [Gap("column", "a.id"), Gap("model", "a")]


def test_ignores_other_packages_and_generic_test_instances() -> None:
    gaps = find_gaps(
        manifest(
            nodes={
                "model.other.b": node("b", description="", package="dbt_utils"),
                "test.p.not_null_a_id": node(
                    "not_null_a_id", "test", description="", path="models/_models.yml"
                ),
            }
        )
    )

    assert gaps == []


def test_reports_undocumented_singular_tests_on_any_platform_path() -> None:
    gaps = find_gaps(
        manifest(
            nodes={"test.p.t": node("assert_x", "test", description="", path="tests\\assert_x.sql")}
        )
    )

    assert gaps == [Gap("test", "assert_x")]


def test_reports_sources_once_and_their_tables_and_columns() -> None:
    def table(name: str, description: str) -> dict[str, Any]:
        return {
            "name": name,
            "source_name": "provider",
            "package_name": PROJECT,
            "source_description": "",
            "description": description,
            "columns": {"col": {"description": ""}},
        }

    gaps = find_gaps(
        manifest(
            sources={
                "source.p.provider.t1": table("t1", ""),
                "source.p.provider.t2": table("t2", "Ok."),
            }
        )
    )

    assert gaps == [
        Gap("column", "provider.t1.col"),
        Gap("column", "provider.t2.col"),
        Gap("source", "provider"),
        Gap("source table", "provider.t1"),
    ]


def test_reports_undocumented_macros_and_arguments() -> None:
    gaps = find_gaps(
        manifest(
            macros={
                "macro.p.m": {
                    "name": "m",
                    "package_name": PROJECT,
                    "description": "",
                    "arguments": [{"name": "x", "description": ""}],
                },
                "macro.dbt.builtin": {"name": "builtin", "package_name": "dbt", "description": ""},
            }
        )
    )

    assert gaps == [Gap("macro", "m"), Gap("macro argument", "m.x")]


def test_catalog_reveals_built_columns_missing_from_yaml() -> None:
    project = manifest(nodes={"model.p.a": node("a", columns={"id": "The ID."})})
    catalog: dict[str, Any] = {"nodes": {"model.p.a": {"columns": {"ID": {}, "extra": {}}}}}

    assert find_gaps(project, catalog) == [Gap("column not in YAML", "a.extra")]
