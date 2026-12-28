"""
Export the configuration models as JSON Schema for TypeScript/JavaScript frontends.

Writes schemas/qontinui-schemas.json, with a definition for each name that
qontinui.config.models exports. With --check it writes nothing, and fails if the file is
not what it would write.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from qontinui.config import models

SCHEMA_FILE = Path(__file__).resolve().parents[1] / "schemas" / "qontinui-schemas.json"

# Exported by the package, but no type of a configuration
NOT_TYPES = {"ACTION_CONFIG_MAP", "get_typed_config"}


def export_schemas() -> dict[str, Any]:
    """
    Get the JSON Schema of every model, enum and union of the configuration.

    Returns:
        Dictionary mapping names to JSON Schema definitions, in alphabetical order
    """
    names = sorted(set(models.__all__) - NOT_TYPES)
    return {name: TypeAdapter(getattr(models, name)).json_schema() for name in names}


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
        Exit code: 1 if the checked file is missing or not current, otherwise 0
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
    if schema_file.exists() and schema_file.read_text(encoding="utf-8") == text:
        print(f"{schema_file} is current")
        return 0
    print(
        f"{schema_file} is not current: run `poetry run python scripts/export_schemas.py`"
        " and commit the file",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
