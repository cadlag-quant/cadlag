# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Lightweight public model provider inventory for Cadlag Starter."""

from __future__ import annotations

import importlib
from dataclasses import asdict, dataclass
from typing import Any

from cadlag_sdk.models.base import BaseModel


@dataclass(frozen=True)
class ModelSpec:
    name: str
    framework: str
    class_path: str
    optional_extra: str
    task_type: str
    output_type: str
    description: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


_MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="tensorflow_basic_lstm",
        framework="tensorflow",
        class_path="cadlag_starter.models.tensorflow.basic_lstm:TensorFlowBasicLSTMModel",
        optional_extra="tensorflow",
        task_type="sequence_regression",
        output_type="regression",
        description="Small TensorFlow LSTM regression model for OHLCV feature windows.",
    ),
    ModelSpec(
        name="pytorch_basic_lstm",
        framework="pytorch",
        class_path="cadlag_starter.models.pytorch.basic_lstm:PyTorchBasicLSTMModel",
        optional_extra="pytorch",
        task_type="sequence_regression",
        output_type="regression",
        description="Small PyTorch LSTM regression model for OHLCV feature windows.",
    ),
    ModelSpec(
        name="sklearn_random_forest",
        framework="sklearn",
        class_path="cadlag_starter.models.sklearn.random_forest:SklearnRandomForestModel",
        optional_extra="sklearn",
        task_type="tabular_regression",
        output_type="regression",
        description="Small sklearn RandomForestRegressor wrapper for tabular feature matrices.",
    ),
)
_MODEL_BY_NAME = {spec.name: spec for spec in _MODEL_SPECS}


def list_models() -> list[dict[str, Any]]:
    """Return public Starter model metadata without importing ML frameworks."""
    return [spec.as_dict() for spec in _MODEL_SPECS]


def get_model(name: str) -> type[BaseModel]:
    """Resolve a public Starter model class by inventory name."""
    try:
        spec = _MODEL_BY_NAME[name]
    except KeyError as exc:
        known = ", ".join(sorted(_MODEL_BY_NAME))
        raise ValueError(f"Unknown Starter model {name!r}. Available models: {known}") from exc

    module_name, class_name = spec.class_path.split(":", maxsplit=1)
    module = importlib.import_module(module_name)
    model_class = getattr(module, class_name)
    if not isinstance(model_class, type) or not issubclass(model_class, BaseModel):
        raise TypeError(f"Inventory entry {name!r} does not resolve to a BaseModel subclass")
    return model_class


__all__ = ["ModelSpec", "get_model", "list_models"]
