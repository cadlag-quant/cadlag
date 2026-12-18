# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Minimal PyTorch trainer for the public Starter LSTM model."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from cadlag_sdk.trainers.base import ArtifactManifest, BaseTrainer, TrainingResult
from cadlag_starter.models.pytorch.basic_lstm import PyTorchBasicLSTMModel
from cadlag_starter.trainers.common import frame_to_supervised_windows, write_model_config_json
from cadlag_starter.trainers.tensorflow_basic import _normalize_config, _require_configured, _training_result


class PyTorchBasicTrainer(BaseTrainer):
    """Small torch trainer suitable for notebook-scale demos."""

    def __init__(self) -> None:
        self.config: dict[str, Any] = {}
        self.model = PyTorchBasicLSTMModel()
        self._history: dict[str, list[float]] = {}
        self._config_json: dict[str, Any] = {}

    def configure(self, config: dict[str, Any]) -> None:
        """Store training configuration."""
        self.config = _normalize_config(config, framework="pytorch")
        self.model = PyTorchBasicLSTMModel(feature_names=self.config["feature_columns"])

    def build_model(self) -> None:
        """Construct the torch-backed model."""
        _require_configured(self.config)
        self.model.build_model(
            [self.config["window_size"], len(self.config["feature_columns"])],
            self.config["output_dims"],
        )

    def fit(self, train_data: Any, val_data: Any, callbacks: list[Any] | None = None) -> TrainingResult:
        """Run a tiny real torch training loop."""
        del callbacks
        if self.model._module is None:
            self.build_model()
        torch = _import_torch()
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

        module = self.model._module
        if module is None:
            raise ValueError("PyTorchBasicTrainer must build a model before fit")
        optimizer = torch.optim.Adam(module.parameters(), lr=self.config["learning_rate"])
        criterion = torch.nn.MSELoss()
        train_tensor = torch.tensor(x_train, dtype=torch.float32)
        target_tensor = torch.tensor(y_train, dtype=torch.float32)
        val_tensor = torch.tensor(x_val, dtype=torch.float32)
        val_target = torch.tensor(y_val, dtype=torch.float32)
        batch_size = self.config["batch_size"]
        losses: list[float] = []
        val_losses: list[float] = []

        start_time = time.perf_counter()
        for _ in range(self.config["epochs"]):
            module.train()
            epoch_losses: list[float] = []
            for start in range(0, len(train_tensor), batch_size):
                batch = train_tensor[start : start + batch_size]
                target = target_tensor[start : start + batch_size]
                optimizer.zero_grad()
                prediction = module(batch)
                loss = criterion(prediction, target)
                loss.backward()
                optimizer.step()
                epoch_losses.append(float(loss.detach().cpu().item()))
            losses.append(float(np.mean(epoch_losses)))

            module.eval()
            with torch.no_grad():
                val_prediction = module(val_tensor)
                val_loss = criterion(val_prediction, val_target)
            val_losses.append(float(val_loss.detach().cpu().item()))

        duration = time.perf_counter() - start_time
        self._history = {"loss": losses, "val_loss": val_losses}
        return _training_result(self._history, duration)

    def save(self, artifact_dir: str) -> ArtifactManifest:
        """Persist model.pt and config.json."""
        if self.model._module is None:
            raise ValueError("PyTorchBasicTrainer must build and fit before save")
        torch = _import_torch()
        artifact_path = Path(artifact_dir)
        artifact_path.mkdir(parents=True, exist_ok=True)
        model_file = "model.pt"
        self._config_json = write_model_config_json(
            artifact_path,
            model_name=self.config["model_name"],
            version_tag=self.config["version_tag"],
            framework="pytorch",
            model_file=model_file,
            model_class="cadlag_starter.models.pytorch.basic_lstm.PyTorchBasicLSTMModel",
            feature_names=self.config["feature_columns"],
            window_size=self.config["window_size"],
            output_type=self.config["output_type"],
            output_dims=self.config["output_dims"],
            training_config=self.config,
        )
        torch.save({"model": self.model._module, "config": self._config_json}, artifact_path / model_file)
        return ArtifactManifest(
            filename=model_file,
            framework="pytorch",
            output_dims=list(self.config["output_dims"]),
            feature_names=list(self.config["feature_columns"]),
            config_json=dict(self._config_json),
        )

    def load(self, artifact_dir: str) -> None:
        """Load a saved PyTorch Starter artifact directory."""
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


def _import_torch() -> Any:
    try:
        import torch
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on optional environment
        raise ImportError("PyTorch trainer support requires installing cadlag-starter[pytorch].") from exc
    return torch


__all__ = ["PyTorchBasicTrainer"]
