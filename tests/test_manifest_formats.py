# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""The manifest-entry ``format`` vocabulary: the Python constant and the two JSON schemas agree."""

from __future__ import annotations

import json
from pathlib import Path

from raptor.schema import manifest

SCHEMAS = Path(__file__).resolve().parent.parent / "docs" / "schemas"


def _format_enum(schema_file):
    """Every ``format`` enum in a schema document (the property is named ``format`` wherever it appears)."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            fmt = node.get("properties", {}).get("format")
            if isinstance(fmt, dict) and "enum" in fmt:
                found.append(frozenset(fmt["enum"]))
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(json.loads((SCHEMAS / schema_file).read_text()))
    return found


def test_msl_is_a_manifest_format():
    # Metal: MSL source in the bundle, compiled at load by the metal backend (the counterpart of ptx).
    assert "msl" in manifest.MANIFEST_FORMATS


def test_schemas_enumerate_exactly_the_manifest_formats():
    for schema in ("manifest-v1.schema.json", "sidecar-v1.schema.json"):
        enums = _format_enum(schema)
        assert enums, f"{schema}: no format enum found"
        assert all(e == manifest.MANIFEST_FORMATS for e in enums), (schema, enums)
