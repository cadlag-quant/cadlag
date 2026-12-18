# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Package metadata tests for the public Starter distribution."""

from __future__ import annotations

import sys
import tomllib
from importlib.metadata import version
from pathlib import Path
from typing import Any


def _pyproject() -> dict[str, Any]:
    return tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())


def test_package_metadata_declares_public_license_and_extras() -> None:
    pyproject = _pyproject()
    project = pyproject["project"]
    optional = project["optional-dependencies"]
    declared_version = project["version"]
    next_major = int(declared_version.split(".", 1)[0]) + 1

    assert project["name"] == "cadlag-starter"
    assert project["license"] == "Apache-2.0"
    assert project["license-files"] == ["LICENSE"]
    assert f"cadlag-sdk>={declared_version},<{next_major}.0" in project["dependencies"]
    assert {"dev", "tensorflow", "pytorch", "sklearn", "ta"}.issubset(optional)
    assert optional["ta"] == ["TA-Lib>=0.4"]


def test_entry_points_are_declared_without_importing_heavy_frameworks() -> None:
    pyproject = _pyproject()
    entry_points = pyproject["project"]["entry-points"]

    assert entry_points["cadlag.models"] == {"starter": "cadlag_starter.models:list_models"}
    assert entry_points["cadlag.strategies"] == {"starter": "cadlag_starter.strategies:list_strategies"}
    assert entry_points["cadlag.features"] == {"starter": "cadlag_starter.features:list_feature_builders"}

    before = set(sys.modules)
    import cadlag_starter

    added = set(sys.modules) - before

    assert cadlag_starter.__version__ == version("cadlag-starter")
    assert not {"tensorflow", "torch", "sklearn", "talib"}.intersection(added)


def test_console_script_points_to_ingest_cli() -> None:
    pyproject = _pyproject()
    scripts = pyproject["project"]["scripts"]
    assert scripts["cadlag-starter-ingest-mt5"] == "cadlag_starter.scripts.ingest_mt5:main"
