# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Small TensorFlow LSTM regression model for public demos."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from cadlag_sdk.models.base import BaseModel

if TYPE_CHECKING:
    from collections.abc import Sequence


def _import_tensorflow() -> Any:
    try:
        import tensorflow as tf
    except (
        ModuleNotFoundError
    ) as exc:  # pragma: no cover - exercised with monkeypatch in optional-extra tests elsewhere
        raise ImportError("TensorFlow support requires installing cadlag-starter[tensorflow].") from exc
    return tf


def _normalize_dims(output_dims: int | Sequence[int]) -> list[int]:
    if isinstance(output_dims, int):
        return [output_dims]
    dims = [int(value) for value in output_dims]
    if not dims or any(value <= 0 for value in dims):
        raise ValueError("output_dims must contain positive integers")
    return dims


class TensorFlowBasicLSTMModel(BaseModel):
    """Minimal Keras LSTM wrapper implementing the SDK model contract."""

    def __init__(self, feature_names: Sequence[str] | None = None) -> None:
        self._model: Any | None = None
        self._feature_names = list(feature_names or [])
        self._input_dims: list[int] = []
        self._output_dims: list[int] = [1]
        self._output_type = "regression"

    def build_model(self, input_dims: Sequence[int], output_dims: int | Sequence[int] = 1) -> Any:
        """Build and compile a tiny Keras LSTM regression model."""
        dims = [int(value) for value in input_dims]
        if len(dims) != 2 or any(value <= 0 for value in dims):
            raise ValueError("input_dims must be [window_size, n_features]")
        self._input_dims = dims
        self._output_dims = _normalize_dims(output_dims)

        tf = _import_tensorflow()
        units = math.prod(self._output_dims)
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=tuple(self._input_dims)),
                tf.keras.layers.LSTM(8),
                tf.keras.layers.Dense(units),
            ]
        )
        model.compile(optimizer="adam", loss="mse")
        self._model = model
        return model

    def load(self, path: str | Path) -> None:
        """Load a Keras model file or an artifact directory containing one."""
        artifact_path = Path(path)
        config: dict[str, Any] = {}
        if artifact_path.is_dir():
            config_path = artifact_path / "config.json"
            if config_path.exists():
                config = json.loads(config_path.read_text())
            model_file = str(config.get("model_file") or "model.keras")
            model_path = artifact_path / model_file
            if not model_path.exists():
                fallback = artifact_path / "model.h5"
                model_path = fallback if fallback.exists() else model_path
        else:
            model_path = artifact_path

        if not model_path.exists():
            raise FileNotFoundError(f"TensorFlow model artifact not found: {model_path}")

        tf = _import_tensorflow()
        self._model = tf.keras.models.load_model(str(model_path))
        self._feature_names = list(config.get("feature_names") or config.get("feature_list") or self._feature_names)
        self._input_dims = [int(value) for value in config.get("input_dims", self._input_dims)]
        self._output_dims = [int(value) for value in config.get("output_dims", self._output_dims)]
        self._output_type = str(config.get("output_type", self._output_type))

    def predict(self, data: Any) -> npt.NDArray[np.float32]:
        """Run inference for a single sequence window."""
        batch = self._as_sequence_batch(data)
        return self.predict_batch(batch[:1], batch_size=1)

    def predict_batch(self, data: Any, batch_size: int = 32) -> npt.NDArray[np.float32]:
        """Run native Keras batch inference."""
        if self._model is None:
            raise ValueError("TensorFlowBasicLSTMModel must be built or loaded before prediction")
        batch = self._as_sequence_batch(data)
        predictions = self._model.predict(batch, batch_size=batch_size, verbose=0)
        return np.asarray(predictions, dtype=np.float32)

    def get_model_info(self) -> dict[str, Any]:
        """Return SDK model metadata."""
        return {
            "name": "tensorflow_basic_lstm",
            "framework": "tensorflow",
            "feature_names": list(self._feature_names),
            "input_dims": list(self._input_dims),
            "output_dims": list(self._output_dims),
            "output_type": self._output_type,
        }

    def _as_sequence_batch(self, data: Any) -> npt.NDArray[np.float32]:
        array = np.asarray(data, dtype=np.float32)
        if array.ndim == 2:
            return array.reshape((1, *array.shape))
        if array.ndim == 3:
            return array
        raise ValueError("TensorFlowBasicLSTMModel expects a 2D window or 3D batch")


__all__ = ["TensorFlowBasicLSTMModel"]
