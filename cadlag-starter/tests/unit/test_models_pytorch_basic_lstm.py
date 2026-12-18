# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the PyTorch Starter LSTM model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cadlag_sdk.models.base import BaseModel
from cadlag_starter.models.pytorch.basic_lstm import PyTorchBasicLSTMModel


def test_pytorch_lstm_extends_base_model() -> None:
    assert issubclass(PyTorchBasicLSTMModel, BaseModel)


def test_pytorch_lstm_builds_real_nn_module() -> None:
    torch = pytest.importorskip("torch")

    wrapper = PyTorchBasicLSTMModel(feature_names=["close", "rsi"])
    module = wrapper.build_model([3, 2], [1])

    assert isinstance(module.lstm, torch.nn.LSTM)
    assert isinstance(module.head, torch.nn.Linear)
    assert wrapper.get_model_info()["framework"] == "pytorch"


def test_pytorch_lstm_loads_runtime_model_pt(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")

    wrapper = PyTorchBasicLSTMModel(feature_names=["close", "rsi"])
    module = wrapper.build_model([3, 2], [1])
    model_path = tmp_path / "model.pt"
    torch.save(
        {
            "model": module,
            "config": {
                "feature_names": ["close", "rsi"],
                "input_dims": [3, 2],
                "output_dims": [1],
                "output_type": "regression",
            },
        },
        model_path,
    )

    loaded = PyTorchBasicLSTMModel()
    loaded.load(model_path)
    predictions = loaded.predict_batch(np.ones((4, 3, 2), dtype=np.float32), batch_size=2)

    assert predictions.shape == (4, 1)
    assert np.isfinite(predictions).all()
