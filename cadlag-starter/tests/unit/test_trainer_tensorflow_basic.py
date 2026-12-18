# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the TensorFlow Starter trainer."""

from __future__ import annotations

import pandas as pd
import pytest

from cadlag_sdk.trainers.base import ArtifactManifest, BaseTrainer, TrainingResult
from cadlag_starter.trainers.tensorflow_basic import TensorFlowBasicTrainer


def _training_frame(rows: int = 18) -> pd.DataFrame:
    values = [float(index) / 10.0 for index in range(rows)]
    return pd.DataFrame(
        {
            "close": values,
            "rsi": [50.0 + value for value in values],
            "next_return": [value * 0.05 for value in values],
        }
    )


def _config() -> dict[str, object]:
    return {
        "model_name": "starter_tensorflow_basic",
        "version_tag": "demo-v1",
        "epochs": 1,
        "batch_size": 4,
        "learning_rate": 0.001,
        "feature_columns": ["close", "rsi"],
        "label_columns": ["next_return"],
        "window_size": 3,
        "output_type": "regression",
        "output_dims": [1],
    }


def test_tensorflow_basic_trainer_satisfies_base_trainer() -> None:
    assert issubclass(TensorFlowBasicTrainer, BaseTrainer)


def test_tensorflow_trainer_refuses_a_config_without_label_columns() -> None:
    config = _config()
    config.pop("label_columns")
    trainer = TensorFlowBasicTrainer()

    with pytest.raises(ValueError, match="label_columns"):
        trainer.configure(config)


def test_tensorflow_basic_trainer_runs_real_keras_fit() -> None:
    pytest.importorskip("tensorflow")
    trainer = TensorFlowBasicTrainer()
    trainer.configure(_config())
    trainer.build_model()
    result = trainer.fit(_training_frame(), _training_frame())

    assert isinstance(result, TrainingResult)
    assert result.epochs_completed == 1
    assert result.history["loss"]


def test_tensorflow_basic_trainer_save_load_round_trip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("tensorflow")
    trainer = TensorFlowBasicTrainer()
    trainer.configure(_config())
    trainer.build_model()
    trainer.fit(_training_frame(), _training_frame())
    manifest = trainer.save(str(tmp_path))

    loaded = TensorFlowBasicTrainer()
    loaded.load(str(tmp_path))
    metrics = loaded.evaluate(_training_frame())

    assert manifest.filename == "model.keras"
    assert "mse" in metrics


def test_tensorflow_basic_trainer_artifact_manifest_matches_config(tmp_path) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("tensorflow")
    trainer = TensorFlowBasicTrainer()
    trainer.configure(_config())
    trainer.build_model()
    trainer.fit(_training_frame(), _training_frame())
    manifest = trainer.save(str(tmp_path))

    assert isinstance(manifest, ArtifactManifest)
    assert manifest.framework == "tensorflow"
    assert manifest.output_dims == [1]
    assert manifest.feature_names == ["close", "rsi"]
    assert manifest.config_json["model_file"] == manifest.filename
