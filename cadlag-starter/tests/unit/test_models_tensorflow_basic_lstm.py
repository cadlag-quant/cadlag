# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the TensorFlow Starter LSTM model."""

from __future__ import annotations

import numpy as np
import pytest

from cadlag_sdk.models.base import BaseModel
from cadlag_starter.models.tensorflow.basic_lstm import TensorFlowBasicLSTMModel


def test_tensorflow_lstm_extends_base_model() -> None:
    assert issubclass(TensorFlowBasicLSTMModel, BaseModel)


def test_tensorflow_lstm_builds_real_keras_model() -> None:
    tf = pytest.importorskip("tensorflow")

    wrapper = TensorFlowBasicLSTMModel(feature_names=["close", "rsi"])
    keras_model = wrapper.build_model([3, 2], [1])

    assert isinstance(keras_model, tf.keras.Model)
    assert wrapper.get_model_info()["framework"] == "tensorflow"


def test_tensorflow_lstm_load_predict_batch_round_trip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("tensorflow")
    wrapper = TensorFlowBasicLSTMModel(feature_names=["close", "rsi"])
    keras_model = wrapper.build_model([3, 2], [1])
    model_path = tmp_path / "model.keras"
    keras_model.save(model_path)

    loaded = TensorFlowBasicLSTMModel(feature_names=["close", "rsi"])
    loaded.load(model_path)
    predictions = loaded.predict_batch(np.ones((4, 3, 2), dtype=np.float32), batch_size=2)

    assert predictions.shape == (4, 1)
    assert np.isfinite(predictions).all()
