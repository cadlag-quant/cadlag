# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the PyTorch Starter trainer."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest

from cadlag_sdk.trainers.base import ArtifactManifest, BaseTrainer, TrainingResult
from cadlag_starter.trainers.pytorch_basic import PyTorchBasicTrainer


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
        "model_name": "starter_pytorch_basic",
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


def test_pytorch_basic_trainer_satisfies_base_trainer() -> None:
    assert issubclass(PyTorchBasicTrainer, BaseTrainer)


def test_pytorch_trainer_refuses_a_config_without_label_columns() -> None:
    config = _config()
    config.pop("label_columns")
    trainer = PyTorchBasicTrainer()

    with pytest.raises(ValueError, match="label_columns"):
        trainer.configure(config)


def test_pytorch_basic_trainer_runs_real_torch_training_loop() -> None:
    pytest.importorskip("torch")
    trainer = PyTorchBasicTrainer()
    trainer.configure(_config())
    trainer.build_model()
    result = trainer.fit(_training_frame(), _training_frame())

    assert isinstance(result, TrainingResult)
    assert result.epochs_completed == 1
    assert result.history["loss"]


def test_pytorch_basic_trainer_saves_runtime_loadable_model_pt(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")

    trainer = PyTorchBasicTrainer()
    trainer.configure(_config())
    trainer.build_model()
    trainer.fit(_training_frame(), _training_frame())
    manifest = trainer.save(str(tmp_path))
    load_checkpoint = cast("Callable[..., dict[str, Any]]", torch.load)
    checkpoint = load_checkpoint(tmp_path / manifest.filename, map_location="cpu", weights_only=False)

    assert manifest.filename == "model.pt"
    assert callable(checkpoint["model"])
    assert checkpoint["config"]["model_file"] == "model.pt"


def test_pytorch_basic_trainer_save_load_round_trip(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    trainer = PyTorchBasicTrainer()
    trainer.configure(_config())
    trainer.build_model()
    trainer.fit(_training_frame(), _training_frame())
    manifest = trainer.save(str(tmp_path))

    loaded = PyTorchBasicTrainer()
    loaded.load(str(tmp_path))
    metrics = loaded.evaluate(_training_frame())

    assert isinstance(manifest, ArtifactManifest)
    assert manifest.framework == "pytorch"
    assert "mse" in metrics
