"""Validate input types, identifiers and project structure."""

import re
from pathlib import Path


def check(condition, text):
    if not condition:
        raise ValueError(text)


def valid_ids(items, field):
    check(
        items
        and len(items) == len(set(items))
        and all(isinstance(x, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", x) for x in items),
        f"Invalid, empty or duplicate {field}: {items}",
    )


def validate_keys(doc):
    """Reject unknown fields without a jsonschema dependency on compute nodes."""
    import json

    schema = json.loads(
        (Path(__file__).resolve().parents[1] / "config/project.schema.json").read_text(encoding="utf8")
    )

    def visit(node, spec, label):
        if "$ref" in spec:
            spec = schema["$defs"][spec["$ref"].split("/")[-1]]
        if "oneOf" in spec:
            for branch in spec["oneOf"]:
                try:
                    visit(node, branch, label)
                    return
                except ValueError:
                    pass
            raise ValueError(f"{label} does not match any allowed configuration")
        if "enum" in spec:
            check(node in spec["enum"], f"{label} must be one of {spec['enum']}")
        if "const" in spec:
            check(node == spec["const"], f"{label} must be {spec['const']}")
        kind = spec.get("type")
        if kind == "object":
            check(
                isinstance(node, dict) and len(node) >= spec.get("minProperties", 0),
                f"Invalid mapping {label}",
            )
            for key in spec.get("required", []):
                check(key in node, f"Missing {label}.{key}")
            for key, child in node.items():
                if "propertyNames" in spec:
                    valid_ids([key], label)
                rule = spec.get("properties", {}).get(key, spec.get("additionalProperties", {}))
                check(rule is not False, f"Unknown key {label}.{key}")
                visit(child, rule, f"{label}.{key}")
        elif kind == "array":
            check(isinstance(node, list) and len(node) >= spec.get("minItems", 0), f"Invalid list {label}")
            if spec.get("uniqueItems"):
                check(len(set(node)) == len(node), f"Duplicate value in {label}")
            for value in node:
                visit(value, spec["items"], label)
        elif kind in ("integer", "number"):
            check(type(node) in ((int,) if kind == "integer" else (int, float)), f"{label} requires {kind}")
            check(
                spec.get("minimum", float("-inf")) <= node <= spec.get("maximum", float("inf"))
                and spec.get("exclusiveMinimum", float("-inf"))
                < node
                < spec.get("exclusiveMaximum", float("inf")),
                f"{label} out of range",
            )
            if "multipleOf" in spec:
                check(node % spec["multipleOf"] == 0, f"{label} requires an even value")
        elif kind == "string":
            check(
                isinstance(node, str) and re.search(spec.get("pattern", "."), node),
                f"Invalid string {label}",
            )

    visit(doc, schema, "project")
