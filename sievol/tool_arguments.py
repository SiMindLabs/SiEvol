"""Strict argument parsing and a closed, offline subset of tool parameter schemas."""

from decimal import Decimal
import json
import math

from .dsh import reject_constant
from .evidence import _unique_fields


def _finite(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite number")
    return Decimal(text)


def strict_json(text):
    return json.loads(
        text,
        object_pairs_hook=_unique_fields,
        parse_constant=reject_constant,
        parse_float=_finite,
    )


class UnsupportedSchema(ValueError):
    """Unknown constraints must not silently turn into a positive check."""


_KEYWORDS = {
    "object": {"properties", "required", "additionalProperties"},
    "array": {"items", "minItems", "maxItems"},
    "string": {"minLength", "maxLength", "enum"},
    "integer": set(),
    "number": set(),
    "boolean": set(),
    "null": set(),
}


def _check_schema(schema):
    # Inspect optional fields too, even if they are absent from this request.
    if not isinstance(schema, dict):
        raise UnsupportedSchema
    kind = schema.get("type")
    if not isinstance(kind, str) or kind not in _KEYWORDS:
        raise UnsupportedSchema
    if set(schema) - {"type", "description", "title"} - _KEYWORDS[kind]:
        raise UnsupportedSchema
    if any(not isinstance(schema.get(k, ""), str) for k in ("description", "title")):
        raise UnsupportedSchema
    if kind == "object":
        props = schema.get("properties", {})
        required = schema.get("required", [])
        if (
            not isinstance(props, dict)
            or not isinstance(required, list)
            or not all(isinstance(k, str) for k in required)
            or len(set(required)) != len(required)
            or type(schema.get("additionalProperties", True)) is not bool
        ):
            raise UnsupportedSchema
        for sub in props.values():
            _check_schema(sub)
    if "items" in schema:
        _check_schema(schema["items"])
    if "enum" in schema:
        values = schema["enum"]
        if (
            not isinstance(values, list)
            or not values
            or not all(isinstance(x, str) for x in values)
            or len(set(values)) != len(values)
        ):
            raise UnsupportedSchema
    for key in ("minItems", "maxItems", "minLength", "maxLength"):
        if key in schema and (type(schema[key]) is not int or schema[key] < 0):
            raise UnsupportedSchema


def _matches(value, schema):
    kind = schema["type"]
    if kind == "object":
        props = schema.get("properties", {})
        return (
            isinstance(value, dict)
            and set(schema.get("required", [])) <= value.keys()
            and (
                schema.get("additionalProperties", True) or value.keys() <= props.keys()
            )
            and all(_matches(value[k], props[k]) for k in value.keys() & props.keys())
        )
    if kind == "array":
        return (
            isinstance(value, list)
            and schema.get("minItems", 0)
            <= len(value)
            <= schema.get("maxItems", len(value))
            and (
                "items" not in schema
                or all(_matches(v, schema["items"]) for v in value)
            )
        )
    if kind == "string":
        return (
            isinstance(value, str)
            and schema.get("minLength", 0)
            <= len(value)
            <= schema.get("maxLength", len(value))
            and ("enum" not in schema or value in schema["enum"])
        )
    if kind == "boolean":
        return type(value) is bool
    if kind == "null":
        return value is None
    if kind == "integer":
        return type(value) is int or (
            isinstance(value, Decimal) and value == value.to_integral_value()
        )
    return type(value) in (int, Decimal)


def check_arguments(requested, started, schema):
    """Return reason codes only. Never reconstruct the target from execution."""
    try:
        args = strict_json(requested)
        if not isinstance(args, dict):
            return ["invalid_arguments"]
    except (ValueError, RecursionError):
        return ["invalid_arguments"]
    issues = []
    if started is not None and requested != started:
        # The SFT target is the actual model output, including serialization.
        issues.append("start_arguments_mismatch")
    if schema is not None:
        try:
            _check_schema(schema)
            if schema["type"] != "object":
                raise UnsupportedSchema
            if not _matches(args, schema):
                issues.append("arguments_schema_mismatch")
        except (UnsupportedSchema, RecursionError):
            issues.append("unsupported_parameters")
    return issues
