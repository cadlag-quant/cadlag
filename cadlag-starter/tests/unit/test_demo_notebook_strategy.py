# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""The SDK demo notebook registers a Starter strategy by its dotted path."""

from __future__ import annotations

import importlib
import json
import re
from pathlib import Path

import cadlag_starter
from cadlag_sdk import BaseStrategy

_NOTEBOOK = Path(cadlag_starter.__file__).parent / "examples" / "sdk_demo.ipynb"


def _source() -> str:
    cells = json.loads(_NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return "\n".join("".join(cell["source"]) for cell in cells)


def test_notebook_registers_the_starter_class_by_dotted_path() -> None:
    (adapter_class,) = re.findall(r'"adapter_class":\s*"([^"]+)"', _source())

    module_name, class_name = adapter_class.rsplit(".", 1)
    resolved = getattr(importlib.import_module(module_name), class_name)

    assert module_name.startswith("cadlag_starter.strategies.")
    assert issubclass(resolved, BaseStrategy)


def test_notebook_sends_no_adapter_module_field() -> None:
    assert "adapter_module" not in _source()
