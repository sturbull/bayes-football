"""Check that every part of the dbt project has a written description.

Reads dbt's manifest.json, written by `dbt parse`. It lists every source, seed, model, test
and macro with its documentation. Optionally also reads catalog.json, written by
`dbt docs generate`, which lists the columns each built model and seed actually has. With the
catalog, a column that exists in the warehouse but is missing from the YAML is reported too.

Only this project's own objects are checked, not dbt's built-in macros. Source tables are
checked only for the columns declared in YAML: raw tables hold every column the provider
sends, most of which the project doesn't use.
"""

from dataclasses import dataclass
from typing import Any

PROJECT = "bayes_football"
DOCUMENTED_NODE_TYPES = frozenset({"model", "seed", "snapshot"})


@dataclass(frozen=True, order=True)
class Gap:
    """One object with no description, e.g. Gap('column', 'fct_standings.points')."""

    kind: str
    name: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.name}"


def _blank(entry: dict[str, Any]) -> bool:
    return not str(entry.get("description") or "").strip()


def _is_singular_test(node: dict[str, Any]) -> bool:
    """Singular tests are SQL files in tests/; generic test instances come from YAML."""
    path = str(node.get("original_file_path", "")).replace("\\", "/")
    return node["resource_type"] == "test" and path.startswith("tests/") and path.endswith(".sql")


def _column_gaps(owner: str, columns: dict[str, dict[str, Any]]) -> list[Gap]:
    return [Gap("column", f"{owner}.{name}") for name, column in columns.items() if _blank(column)]


def find_gaps(manifest: dict[str, Any], catalog: dict[str, Any] | None = None) -> list[Gap]:
    """Return every undocumented object in the project, sorted."""
    gaps: list[Gap] = []

    for unique_id, node in manifest["nodes"].items():
        if node["package_name"] != PROJECT:
            continue
        name = node["name"]
        if _is_singular_test(node):
            if _blank(node):
                gaps.append(Gap("test", name))
            continue
        if node["resource_type"] not in DOCUMENTED_NODE_TYPES:
            continue
        if _blank(node):
            gaps.append(Gap(node["resource_type"], name))
        gaps.extend(_column_gaps(name, node.get("columns", {})))
        if catalog is not None and unique_id in catalog.get("nodes", {}):
            declared = {column.lower() for column in node.get("columns", {})}
            built = catalog["nodes"][unique_id]["columns"]
            gaps.extend(
                Gap("column not in YAML", f"{name}.{column.lower()}")
                for column in built
                if column.lower() not in declared
            )

    for source in manifest["sources"].values():
        if source["package_name"] != PROJECT:
            continue
        name = f"{source['source_name']}.{source['name']}"
        if not str(source.get("source_description") or "").strip():
            gaps.append(Gap("source", source["source_name"]))
        if _blank(source):
            gaps.append(Gap("source table", name))
        gaps.extend(_column_gaps(name, source.get("columns", {})))

    for macro in manifest["macros"].values():
        if macro["package_name"] != PROJECT:
            continue
        if _blank(macro):
            gaps.append(Gap("macro", macro["name"]))
        gaps.extend(
            Gap("macro argument", f"{macro['name']}.{argument['name']}")
            for argument in macro.get("arguments", [])
            if _blank(argument)
        )

    # A source's description is repeated on each of its tables, so dedupe before sorting.
    return sorted(set(gaps))
