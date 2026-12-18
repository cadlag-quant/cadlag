# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Small sklearn RandomForestRegressor wrapper for public demos."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from cadlag_sdk.models.base import BaseModel


def _import_sklearn_stack() -> tuple[Any, Any]:
    try:
        ensemble = importlib.import_module("sklearn.ensemble")
        joblib = importlib.import_module("joblib")
    except ModuleNotFoundError as exc:
        raise ImportError("sklearn support requires installing cadlag-starter[sklearn].") from exc
    return ensemble.RandomForestRegressor, joblib


class SklearnRandomForestModel(BaseModel):
    """RandomForestRegressor wrapper implementing the SDK model contract."""

    def __init__(self, feature_names: list[str] | None = None) -> None:
        self._model: Any | None = None
        self._feature_names = list(feature_names or [])
        self._output_dims = [1]
        self._output_type = "regression"

    def build_model(self, **kwargs: Any) -> Any:
        """Build a small deterministic RandomForestRegressor."""
        random_forest, _ = _import_sklearn_stack()
        params = {"n_estimators": 16, "random_state": 20260523, **kwargs}
        self._model = random_forest(**params)
        return self._model

    def fit(self, features: Any, target: Any) -> SklearnRandomForestModel:
        """Fit the wrapped regressor for small demos and tests."""
        model = self._model
        if model is None:
            model = self.build_model()
            self._model = model
        model.fit(np.asarray(features, dtype=np.float32), np.asarray(target, dtype=np.float32))
        return self

    def load(self, path: str | Path) -> None:
        """Load a joblib model file or an artifact directory containing one."""
        artifact_path = Path(path)
        config: dict[str, Any] = {}
        if artifact_path.is_dir():
            config_path = artifact_path / "config.json"
            if config_path.exists():
                config = json.loads(config_path.read_text())
            model_path = artifact_path / str(config.get("model_file") or "model.joblib")
        else:
            model_path = artifact_path

        if not model_path.exists():
            raise FileNotFoundError(f"sklearn model artifact not found: {model_path}")
        _, joblib = _import_sklearn_stack()
        self._model = joblib.load(model_path)
        self._feature_names = list(config.get("feature_names") or config.get("feature_list") or self._feature_names)
        self._output_dims = [int(value) for value in config.get("output_dims", self._output_dims)]
        self._output_type = str(config.get("output_type", self._output_type))

    def predict(self, data: Any) -> npt.NDArray[np.float32]:
        """Run inference for a single feature vector."""
        batch = np.asarray(data, dtype=np.float32)
        if batch.ndim == 1:
            batch = batch.reshape(1, -1)
        return self.predict_batch(batch)[:1]

    def predict_batch(self, data: Any, batch_size: int = 32) -> npt.NDArray[np.float32]:
        """Run batch inference with the wrapped regressor."""
        del batch_size
        if self._model is None:
            raise ValueError("SklearnRandomForestModel must be built or loaded before prediction")
        batch = np.asarray(data, dtype=np.float32)
        if batch.ndim == 1:
            batch = batch.reshape(1, -1)
        predictions = np.asarray(self._model.predict(batch), dtype=np.float32)
        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)
        return predictions

    def get_model_info(self) -> dict[str, Any]:
        """Return SDK model metadata."""
        return {
            "name": "sklearn_random_forest",
            "framework": "sklearn",
            "feature_names": list(self._feature_names),
            "output_dims": list(self._output_dims),
            "output_type": self._output_type,
        }


__all__ = ["SklearnRandomForestModel"]
