# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Reads a strategy's selected parameters from a JSON file for the SDK clients."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

from cadlag_sdk.client.exceptions import ValidationError





def resolve_selected_params(value: object) -> object:
    """Return the value to send as ``selected_params``.

    ``None`` stays ``None``; a mapping becomes a plain ``dict``; a ``str`` or ``os.PathLike`` is a
    path to a UTF-8 JSON file whose top-level object is returned. A value of any other type is
    returned as given, for the platform to refuse.
    """
    if value is None:
        return None
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str | os.PathLike):
        return _read_object(value)
    return value


def with_selected_params(payload: dict[str, Any]) -> dict[str, Any]:
    """Return ``payload`` with its ``selected_params`` resolved, or ``payload`` itself when it has none."""
    if "selected_params" not in payload:
        return payload
    return {**payload, "selected_params": resolve_selected_params(payload["selected_params"])}


def _read_object(path: str | os.PathLike[str]) -> dict[str, Any]:
    name = os.fspath(path)
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except (OSError, UnicodeDecodeError) as exc:
        raise ValidationError(f"selected_params file {name} cannot be read: {exc}") from exc
    try:
        loaded = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"selected_params file {name} is not valid JSON: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ValidationError(f"selected_params file {name} holds a JSON {_json_kind(loaded)}, not an object")
    return loaded


def _json_kind(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int | float):
        return "number"
    if isinstance(value, str):
        return "string"
    return "array"
