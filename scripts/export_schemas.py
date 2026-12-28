"""
Export the configuration models as JSON Schema for TypeScript/JavaScript frontends.

Writes schemas/qontinui-schemas.json, with a definition for each name that
qontinui.config.models exports. With --check it writes nothing, and fails if the file is
not what it would write.

Some definitions come from classes of the qontinui-schemas package. The file marks them, and
the check does not fail for a difference in them, because that package changes on its own.
"""

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, TypeAdapter
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue
from pydantic_core import core_schema

from qontinui.config import models

SCHEMA_FILE = Path(__file__).resolve().parents[1] / "schemas" / "qontinui-schemas.json"

# Exported by the package, but no type of a configuration
NOT_TYPES = {"ACTION_CONFIG_MAP", "get_typed_config"}

OTHER_PACKAGE = "qontinui_schemas"
MARK = "x-from-qontinui-schemas"
"""In a definition, what comes from the other package: true for all of it, or the names of
the properties that its class inherits."""


def is_from_other_package(cls: type) -> bool:
    return cls.__module__.partition(".")[0] == OTHER_PACKAGE


def inherited_properties(cls: type[BaseModel]) -> list[str]:
    """Get the properties of a model that a class of the other package declares."""
    names = []
    for name, field in cls.model_fields.items():
        owner = next(base for base in cls.__mro__ if name in inspect.get_annotations(base))
        if is_from_other_package(owner):
            names.append(field.alias or name)
    return sorted(names)


class MarkingGenerator(GenerateJsonSchema):
    """Generates JSON Schema that marks what comes from the other package."""

    def model_schema(self, schema: core_schema.ModelSchema) -> JsonSchemaValue:
        result = super().model_schema(schema)
        cls = schema["cls"]
        if is_from_other_package(cls):
            result[MARK] = True
        elif inherited := inherited_properties(cls):
            result[MARK] = inherited
        return result

    def enum_schema(self, schema: core_schema.EnumSchema) -> JsonSchemaValue:
        result = super().enum_schema(schema)
        if is_from_other_package(schema["cls"]):
            result[MARK] = True
        return result


def own_part(definition: dict[str, Any]) -> dict[str, Any]:
    """
    Get what this repository says in a definition and in its nested definitions.

    A class that inherits properties may inherit whether it allows others too, so
    additionalProperties counts as inherited with them.
    """
    own = {key: value for key, value in definition.items() if key not in (MARK, "$defs")}
    if inherited := definition.get(MARK):
        own.pop("additionalProperties", None)
        properties = own.pop("properties", {})
        own["properties"] = {k: v for k, v in properties.items() if k not in inherited}
        own["required"] = [k for k in own.pop("required", []) if k not in inherited]
    own["$defs"] = own_definitions(definition.get("$defs", {}))
    return own


def own_definitions(definitions: dict[str, Any]) -> dict[str, Any]:
    """Get the own part of each definition that is not all from the other package."""
    return {
        name: own_part(definition)
        for name, definition in definitions.items()
        if definition.get(MARK) is not True
    }


def own_text(text: str) -> str:
    """
    Get the text of a schema file without what comes from the other package.

    Which names have a definition is up to this repository, so all of them count.
    """
    document = json.loads(text)
    definitions = document["definitions"]
    own = {"names": list(definitions), "definitions": own_definitions(definitions)}
    return json.dumps({**document, **own})


def export_schemas() -> dict[str, Any]:
    """
    Get the JSON Schema of every model, enum and union of the configuration.

    Returns:
        Dictionary mapping names to JSON Schema definitions, in alphabetical order
    """
    names = sorted(set(models.__all__) - NOT_TYPES)
    return {
        name: TypeAdapter(getattr(models, name)).json_schema(schema_generator=MarkingGenerator)
        for name in names
    }


def render() -> str:
    """Get the whole text of the schema file."""
    document = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "Qontinui Schema Definitions",
        "description": "JSON Schema definitions for Qontinui Pydantic models",
        "version": "1.0.0",
        "definitions": export_schemas(),
    }
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def main(arguments: list[str] | None = None, schema_file: Path = SCHEMA_FILE) -> int:
    """
    Write the schema file, or check it.

    Returns:
        Exit code: 1 if the checked file is missing, or differs in what this repository
        defines, otherwise 0
    """
    parser = argparse.ArgumentParser(description="Export the configuration models as JSON Schema.")
    parser.add_argument(
        "--check", action="store_true", help="write nothing, and fail if the file is not current"
    )
    text = render()
    if not parser.parse_args(arguments).check:
        schema_file.write_text(text, encoding="utf-8", newline="\n")
        print(f"Wrote {schema_file}")
        return 0
    if schema_file.exists():
        checked = schema_file.read_text(encoding="utf-8")
        if checked == text:
            print(f"{schema_file} is current")
            return 0
        if own_text(checked) == own_text(text):
            print(
                f"Notice: {schema_file} differs only in what comes from {OTHER_PACKAGE}."
                " `poetry run python scripts/export_schemas.py` updates it"
            )
            return 0
    print(
        f"{schema_file} is not current: run `poetry run python scripts/export_schemas.py`"
        " and commit the file",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
