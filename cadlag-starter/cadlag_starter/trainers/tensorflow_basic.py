# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Minimal TensorFlow trainer for the public Starter LSTM model."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from cadlag_sdk.trainers.base import ArtifactManifest, BaseTrainer, TrainingResult
from cadlag_starter.models.tensorflow.basic_lstm import TensorFlowBasicLSTMModel
from cadlag_starter.trainers.common import frame_to_supervised_windows, write_model_config_json


class TensorFlowBasicTrainer(BaseTrainer):
    """Small Keras trainer suitable for notebook-scale demos."""

    def __init__(self) -> None:
        self.config: dict[str, Any] = {}
        self.model = TensorFlowBasicLSTMModel()
        self._history: dict[str, list[float]] = {}
        self._config_json: dict[str, Any] = {}

    def configure(self, config: dict[str, Any]) -> None:
        """Store training configuration."""
        self.config = _normalize_config(config, framework="tensorflow")
        self.model = TensorFlowBasicLSTMModel(feature_names=self.config["feature_columns"])

    def build_model(self) -> None:
        """Construct the Keras model."""
        _require_configured(self.config)
        self.model.build_model(
            [self.config["window_size"], len(self.config["feature_columns"])],
            self.config["output_dims"],
        )

    def fit(self, train_data: Any, val_data: Any, callbacks: list[Any] | None = None) -> TrainingResult:
        """Run a tiny real Keras training loop."""
        if self.model._model is None:
            self.build_model()
        x_train, y_train = frame_to_supervised_windows(
            train_data,
            feature_columns=self.config["feature_columns"],
            label_columns=self.config["label_columns"],
            window_size=self.config["window_size"],
        )
        x_val, y_val = frame_to_supervised_windows(
            val_data,
            feature_columns=self.config["feature_columns"],
            label_columns=self.config["label_columns"],
            window_size=self.config["window_size"],
        )

        start = time.perf_counter()
        keras_model = self.model._model
        if keras_model is None:
            raise ValueError("TensorFlowBasicTrainer must build a model before fit")
        history = keras_model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            epochs=self.config["epochs"],
            batch_size=self.config["batch_size"],
            callbacks=callbacks or [],
            verbose=0,
        ).history
        duration = time.perf_counter() - start
        self._history = {key: [float(value) for value in values] for key, values in history.items()}
        return _training_result(self._history, duration)

    def save(self, artifact_dir: str) -> ArtifactManifest:
        """Persist model.keras and config.json."""
        if self.model._model is None:
            raise ValueError("TensorFlowBasicTrainer must build and fit before save")
        artifact_path = Path(artifact_dir)
        artifact_path.mkdir(parents=True, exist_ok=True)
        model_file = "model.keras"
        self.model._model.save(artifact_path / model_file)
        self._config_json = write_model_config_json(
            artifact_path,
            model_name=self.config["model_name"],
            version_tag=self.config["version_tag"],
            framework="tensorflow",
            model_file=model_file,
            model_class="cadlag_starter.models.tensorflow.basic_lstm.TensorFlowBasicLSTMModel",
            feature_names=self.config["feature_columns"],
            window_size=self.config["window_size"],
            output_type=self.config["output_type"],
            output_dims=self.config["output_dims"],
            training_config=self.config,
        )
        return ArtifactManifest(
            filename=model_file,
            framework="tensorflow",
            output_dims=list(self.config["output_dims"]),
            feature_names=list(self.config["feature_columns"]),
            config_json=dict(self._config_json),
        )

    def load(self, artifact_dir: str) -> None:
        """Load a saved TensorFlow Starter artifact directory."""
        artifact_path = Path(artifact_dir)
        config_path = artifact_path / "config.json"
        self._config_json = json.loads(config_path.read_text()) if config_path.exists() else {}
        self.configure(
            self._config_json.get("training_config") or self._config_json.get("extras", {}).get("training_config", {})
        )
        self.model.load(artifact_path)

    def evaluate(self, data: Any, **kwargs: Any) -> dict[str, float]:
        """Evaluate mean squared error on a tabular frame."""
        del kwargs
        x_data, y_data = frame_to_supervised_windows(
            data,
            feature_columns=self.config["feature_columns"],
            label_columns=self.config["label_columns"],
            window_size=self.config["window_size"],
        )
        predictions = self.model.predict_batch(x_data)
        return {"mse": float(np.mean((predictions - y_data) ** 2))}


def _normalize_config(config: dict[str, Any], *, framework: str) -> dict[str, Any]:
    raw = dict(config)
    feature_columns = raw.get("feature_columns") or raw.get("feature_list") or raw.get("feature_names")
    if isinstance(feature_columns, str):
        feature_columns = [feature_columns]
    raw_labels = raw.get("label_columns")
    if raw_labels is None or isinstance(raw_labels, str):
        label_columns: list[str] = []
    else:
        label_columns = [str(column) for column in raw_labels]
    normalized = {
        "model_name": str(raw.get("model_name", f"starter_{framework}_basic_lstm")),
        "version_tag": str(raw.get("version_tag", "starter-demo")),
        "framework": framework,
        "epochs": int(raw.get("epochs", 1)),
        "batch_size": int(raw.get("batch_size", 8)),
        "learning_rate": float(raw.get("learning_rate", 0.001)),
        "feature_columns": [str(column) for column in feature_columns or []],
        "label_columns": label_columns,
        "window_size": int(raw.get("window_size", 3)),
        "output_type": str(raw.get("output_type", "regression")),
        "output_dims": [int(value) for value in raw.get("output_dims", [1])],
        "device": str(raw.get("device", "cpu")),
        "checkpoint_dir": str(raw.get("checkpoint_dir", "")),
    }
    _require_configured(normalized)
    return normalized


def _require_configured(config: dict[str, Any]) -> None:
    if not config.get("feature_columns"):
        raise ValueError("feature_columns must not be empty")
    if not config.get("label_columns"):
        raise ValueError("label_columns must be a non-empty list")
    if int(config.get("window_size", 0)) < 1:
        raise ValueError("window_size must be at least 1")


def _training_result(history: dict[str, list[float]], duration_seconds: float) -> TrainingResult:
    train_loss = history.get("loss", [])
    val_loss = history.get("val_loss", train_loss)
    best_epoch = int(val_loss.index(min(val_loss))) if val_loss else 0
    return TrainingResult(
        epochs_completed=len(train_loss),
        final_train_loss=float(train_loss[-1]) if train_loss else 0.0,
        final_val_loss=float(val_loss[-1]) if val_loss else 0.0,
        best_epoch=best_epoch,
        best_val_loss=float(min(val_loss)) if val_loss else 0.0,
        history=history,
        duration_seconds=duration_seconds,
    )


__all__ = ["TensorFlowBasicTrainer"]
