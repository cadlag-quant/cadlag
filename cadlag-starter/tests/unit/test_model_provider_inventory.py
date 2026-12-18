# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the public model provider inventory."""

from __future__ import annotations

import sys
from importlib.metadata import entry_points

from cadlag_sdk.models.base import BaseModel


def test_list_models_is_lightweight() -> None:
    before = set(sys.modules)
    from cadlag_starter.models import list_models

    models = list_models()
    added = set(sys.modules) - before

    assert {model["name"] for model in models} == {
        "tensorflow_basic_lstm",
        "pytorch_basic_lstm",
        "sklearn_random_forest",
    }
    assert not any(name == "tensorflow" or name.startswith("tensorflow.") for name in added)
    assert not any(name == "torch" or name.startswith("torch.") for name in added)
    assert not any(name == "sklearn" or name.startswith("sklearn.") for name in added)


def test_get_model_resolves_public_classes() -> None:
    from cadlag_starter.models import get_model

    for name in ["tensorflow_basic_lstm", "pytorch_basic_lstm", "sklearn_random_forest"]:
        model_class = get_model(name)
        assert issubclass(model_class, BaseModel)


def test_entry_point_inventory_loads_without_heavy_framework_imports() -> None:
    before = set(sys.modules)
    starter_entry_points = [entry for entry in entry_points(group="cadlag.models") if entry.name == "starter"]

    assert starter_entry_points
    list_models = starter_entry_points[0].load()
    models = list_models()
    added = set(sys.modules) - before

    assert len(models) == 3
    assert not any(name == "tensorflow" or name.startswith("tensorflow.") for name in added)
    assert not any(name == "torch" or name.startswith("torch.") for name in added)
    assert not any(name == "sklearn" or name.startswith("sklearn.") for name in added)
