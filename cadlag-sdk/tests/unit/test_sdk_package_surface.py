# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the SDK package surface after the legacy utility modules were retired."""





from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import re
import sys
import tomllib
from pathlib import Path

import pytest

import cadlag_sdk

_RETIRED_MODULES = ("config_schema", "data_process", "env_setting", "symbol_alias", "feature_builder")
_LEGACY_SCIENCE_STACK = ("scikit-learn", "scipy", "joblib")
_SDK_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def _requirement_name(requirement: str) -> str:
    name = re.split(r"[\s<>=!~;\[(]", requirement.strip(), maxsplit=1)[0]
    return name.lower().replace("_", "-")


@pytest.mark.parametrize("name", _RETIRED_MODULES)
def test_legacy_utility_modules_are_absent(name: str) -> None:
    module_name = f"{cadlag_sdk.__name__}.{name}"

    assert importlib.util.find_spec(module_name) is None
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module_name)
    assert not hasattr(cadlag_sdk, name)


def _runtime_requirements() -> tuple[set[str], set[str]]:
    installed = importlib.metadata.requires("cadlag-sdk") or []
    installed_runtime = {_requirement_name(req) for req in installed if "extra ==" not in req}
    declared = tomllib.loads(_SDK_PYPROJECT.read_text(encoding="utf-8"))["project"]["dependencies"]
    return {_requirement_name(req) for req in declared}, installed_runtime


def test_sdk_requirements_exclude_legacy_science_stack() -> None:
    declared_runtime, installed_runtime = _runtime_requirements()

    for package in _LEGACY_SCIENCE_STACK:
        assert package not in declared_runtime, f"pyproject.toml still requires {package}"
        assert package not in installed_runtime, f"installed cadlag-sdk metadata still requires {package}"


def test_sdk_requirements_exclude_talib() -> None:
    declared_runtime, installed_runtime = _runtime_requirements()

    assert "ta-lib" not in declared_runtime
    assert "ta-lib" not in installed_runtime


def test_sdk_exports_feature_contract() -> None:
    from cadlag_sdk import features

    assert cadlag_sdk.BaseFeatureBuilder is features.BaseFeatureBuilder
    assert cadlag_sdk.FeatureConfig is features.FeatureConfig
    assert {"BaseFeatureBuilder", "FeatureConfig"}.issubset(cadlag_sdk.__all__)
    for name in ("FeatureGroupDef", "FeatureSettingDef", "check_builder_conformance", "discover_feature_builders"):
        assert name in features.__all__
    assert features.FEATURES_ENTRY_POINT_GROUP == "cadlag.features"


def test_feature_contract_imports_without_legacy_libraries(monkeypatch: pytest.MonkeyPatch) -> None:
    blocked = [f"{cadlag_sdk.__name__}.{name}" for name in ("config_schema", "data_process", "feature_builder")]
    blocked += ["joblib", "sklearn", "scipy", "talib"]
    for module_name in blocked:
        monkeypatch.setitem(sys.modules, module_name, None)
    for module_name in [name for name in sys.modules if name.startswith(f"{cadlag_sdk.__name__}.features")]:
        monkeypatch.delitem(sys.modules, module_name)
    monkeypatch.delattr(cadlag_sdk, "features")

    module = importlib.import_module(f"{cadlag_sdk.__name__}.features")

    assert callable(module.compose_features)


def test_sdk_exports_label_contract() -> None:
    from cadlag_sdk import labels

    assert cadlag_sdk.LabelSpec is labels.LabelSpec
    assert cadlag_sdk.BaseLabelBuilder is labels.BaseLabelBuilder
    assert cadlag_sdk.compose_labels is labels.compose_labels
    assert {"LabelSpec", "BaseLabelBuilder", "compose_labels"}.issubset(cadlag_sdk.__all__)
    expected = {
        "BaseLabelBuilder",
        "ForwardBinned",
        "ForwardChange",
        "ForwardReturn",
        "ForwardValue",
        "LabelBuildError",
        "LabelColumn",
        "LabelConformanceError",
        "LabelSchema",
        "LabelSpec",
        "check_label_builder_conformance",
        "compose_labels",
        "sample_window_ends",
    }
    assert expected.issubset(labels.__all__)
    for name in labels.__all__:
        assert hasattr(labels, name), name
    assert issubclass(labels.LabelConformanceError, labels.LabelBuildError)
    assert issubclass(labels.LabelBuildError, ValueError)


def test_label_contract_imports_without_legacy_libraries(monkeypatch: pytest.MonkeyPatch) -> None:
    blocked = [f"{cadlag_sdk.__name__}.{name}" for name in ("config_schema", "data_process", "feature_builder")]
    blocked += ["joblib", "sklearn", "scipy", "talib"]
    for module_name in blocked:
        monkeypatch.setitem(sys.modules, module_name, None)
    for module_name in [name for name in sys.modules if name.startswith(f"{cadlag_sdk.__name__}.labels")]:
        monkeypatch.delitem(sys.modules, module_name)
    monkeypatch.delattr(cadlag_sdk, "labels")

    module = importlib.import_module(f"{cadlag_sdk.__name__}.labels")

    assert callable(module.compose_labels)
    assert callable(module.check_label_builder_conformance)
    assert callable(module.sample_window_ends)
