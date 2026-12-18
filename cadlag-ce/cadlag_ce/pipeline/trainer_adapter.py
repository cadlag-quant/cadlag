# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Adapter for framework implementations that do not implement TrainerInterface directly."""

from __future__ import annotations

import time
from dataclasses import is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cadlag_ce.core.protocols import ArtifactManifest, TrainingResult
from cadlag_ce.pipeline.input_shaper import SlidingWindowShaper

if TYPE_CHECKING:
    import polars as pl

    from cadlag_ce.core.protocols import InputShaper


class MLFrameworkTrainerAdapter:
    """Wrap framework-specific training implementations behind the trainer contract."""

    CAPABILITY_KEY: str = "trainer_interface"

    def __init__(self, framework_impl: Any, input_shaper: InputShaper | None = None) -> None:
        self._impl = framework_impl
        self._input_shaper = input_shaper if input_shaper is not None else SlidingWindowShaper()
        self._config: dict[str, Any] = {}

    def configure(self, config: dict[str, Any]) -> None:
        """Store training configuration and pass it to the wrapped framework."""

        self._config = dict(config)
        if hasattr(self._impl, "set_config"):
            self._impl.set_config(self._config)
        elif hasattr(self._impl, "configure"):
            self._impl.configure(self._config)

    def build_model(self) -> None:
        """Build and compile the wrapped model when compile support exists."""

        self._impl.build_model()
        if hasattr(self._impl, "compile_model"):
            self._impl.compile_model()

    def fit(
        self,
        train_data: pl.DataFrame,
        val_data: pl.DataFrame,
        callbacks: list[Any] | None = None,
    ) -> TrainingResult:
        """Shape feature frames, delegate fitting, and normalize the result."""

        model_config = _model_config_from_training_config(self._config)
        x_train, y_train = self._input_shaper.shape_training_data(train_data, model_config)
        x_val, y_val = self._input_shaper.shape_training_data(val_data, model_config)

        start = time.perf_counter()
        raw_result = self._impl.fit(x_train, y_train, x_val, y_val, callbacks=callbacks)
        duration = time.perf_counter() - start
        return _normalize_training_result(raw_result, self._config, duration)

    def save(self, artifact_dir: str) -> ArtifactManifest:
        """Persist the wrapped model and return a manifest for registration."""

        Path(artifact_dir).mkdir(parents=True, exist_ok=True)
        if hasattr(self._impl, "set_model_path"):
            self._impl.set_model_path(artifact_dir)
        self._impl.save_model()
        if hasattr(self._impl, "save_json_config"):
            self._impl.save_json_config(artifact_dir)

        config = self._load_config_json(artifact_dir)
        return ArtifactManifest(
            filename=self._get_model_filename(config),
            framework=self._get_framework_name(config),
            output_dims=list(config.get("output_dims", [config.get("n_classes", 1)])),
            feature_names=list(config.get("feature_list", config.get("feature_names", []))),
            config_json=dict(config),
            extra_files=config.get("extra_files"),
        )

    def load(self, artifact_dir: str) -> None:
        """Restore the wrapped model from an artifact directory."""

        if hasattr(self._impl, "load_model"):
            self._impl.load_model(artifact_dir)
        elif hasattr(self._impl, "load"):
            self._impl.load(artifact_dir)

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Delegate checkpoint recovery to the wrapped framework when available."""

        if hasattr(self._impl, "load_checkpoint"):
            self._impl.load_checkpoint(checkpoint_path)
        else:
            self.load(checkpoint_path)

    def _load_config_json(self, artifact_dir: str) -> dict[str, Any]:
        if hasattr(self._impl, "load_json_config"):
            raw_config = self._impl.load_json_config(artifact_dir)
            if isinstance(raw_config, dict):
                return raw_config
        return _model_config_from_training_config(self._config)

    def _get_model_filename(self, config: dict[str, Any]) -> str:
        if hasattr(self._impl, "get_model_filename"):
            return str(self._impl.get_model_filename())
        return str(config.get("model_file", "model.bin"))

    def _get_framework_name(self, config: dict[str, Any]) -> str:
        if hasattr(self._impl, "get_framework_name"):
            return str(self._impl.get_framework_name())
        return str(config.get("framework", "unknown"))


def _model_config_from_training_config(config: dict[str, Any]) -> dict[str, Any]:
    raw = config.get("model_config")
    if isinstance(raw, dict):
        return dict(raw)
    return dict(config)


def _normalize_training_result(raw_result: Any, config: dict[str, Any], duration_seconds: float) -> TrainingResult:
    if isinstance(raw_result, TrainingResult):
        return raw_result
    if is_dataclass(raw_result):
        values = raw_result.__dict__
        return TrainingResult(**values)
    if hasattr(raw_result, "__dict__") and all(
        hasattr(raw_result, field) for field in TrainingResult.__dataclass_fields__
    ):
        return TrainingResult(**{field: getattr(raw_result, field) for field in TrainingResult.__dataclass_fields__})

    history = raw_result if isinstance(raw_result, dict) else {}
    train_losses = _float_list(history.get("loss", []))
    val_losses = _float_list(history.get("val_loss", []))
    epochs_completed = int(config.get("epochs", len(train_losses) or len(val_losses) or 0))
    best_epoch = int(val_losses.index(min(val_losses))) if val_losses else 0
    return TrainingResult(
        epochs_completed=epochs_completed,
        final_train_loss=train_losses[-1] if train_losses else 0.0,
        final_val_loss=val_losses[-1] if val_losses else 0.0,
        best_epoch=best_epoch,
        best_val_loss=min(val_losses) if val_losses else 0.0,
        history={str(key): _float_list(value) for key, value in history.items()},
        duration_seconds=duration_seconds,
    )


def _float_list(value: Any) -> list[float]:
    if isinstance(value, list | tuple):
        return [float(item) for item in value]
    return []
