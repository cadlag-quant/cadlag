# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for shared Starter trainer helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cadlag_starter.trainers.common import frame_to_supervised_windows, write_model_config_json


def test_frame_to_supervised_windows_uses_ordered_features() -> None:
    frame = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0],
            "b": [10.0, 20.0, 30.0, 40.0],
            "next_return": [0.1, 0.2, 0.3, 0.4],
        }
    )

    x_data, y_data = frame_to_supervised_windows(
        frame,
        feature_columns=["b", "a"],
        label_columns=["next_return"],
        window_size=3,
    )

    assert x_data.shape == (2, 3, 2)
    assert y_data.shape == (2, 1)
    np.testing.assert_array_equal(x_data[0, :, 0], np.array([10.0, 20.0, 30.0], dtype=np.float32))
    np.testing.assert_array_equal(x_data[0, :, 1], np.array([1.0, 2.0, 3.0], dtype=np.float32))
    np.testing.assert_array_equal(y_data[:, 0], np.array([0.3, 0.4], dtype=np.float32))


def test_frame_to_supervised_windows_ends_windows_only_on_sample_rows() -> None:
    frame = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "next_return": pd.Series([0.1, pd.NA, 0.3, float("nan"), 0.5, pd.NA], dtype="Float64"),
        }
    )

    x_data, y_data = frame_to_supervised_windows(
        frame,
        feature_columns=["a"],
        label_columns=["next_return"],
        window_size=3,
    )

    assert x_data.shape == (2, 3, 1)
    assert y_data.shape == (2, 1)
    np.testing.assert_array_equal(x_data[0, :, 0], np.array([1.0, 2.0, 3.0], dtype=np.float32))
    np.testing.assert_array_equal(x_data[1, :, 0], np.array([3.0, 4.0, 5.0], dtype=np.float32))
    np.testing.assert_array_equal(y_data[:, 0], np.array([0.3, 0.5], dtype=np.float32))


def test_frame_to_supervised_windows_returns_one_target_column_per_label_column() -> None:
    frame = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0],
            "ret_1": [0.1, 0.2, 0.3, 0.4],
            "ret_5": [1.0, 2.0, 3.0, 4.0],
        }
    )

    x_data, y_data = frame_to_supervised_windows(
        frame,
        feature_columns=["a"],
        label_columns=["ret_5", "ret_1"],
        window_size=2,
    )

    assert x_data.shape == (3, 2, 1)
    assert y_data.shape == (3, 2)
    np.testing.assert_array_equal(y_data[:, 0], np.array([2.0, 3.0, 4.0], dtype=np.float32))
    np.testing.assert_array_equal(y_data[:, 1], np.array([0.2, 0.3, 0.4], dtype=np.float32))


def test_frame_to_supervised_windows_refuses_empty_label_columns() -> None:
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0], "next_return": [0.1, 0.2, 0.3]})

    with pytest.raises(ValueError, match="label_columns"):
        frame_to_supervised_windows(
            frame,
            feature_columns=["a"],
            label_columns=[],
            window_size=2,
        )


def test_model_config_json_contains_runtime_fields(tmp_path: Path) -> None:
    config = write_model_config_json(
        tmp_path,
        model_name="starter_tf",
        version_tag="demo-v1",
        framework="tensorflow",
        model_file="model.keras",
        model_class="cadlag_starter.models.tensorflow.basic_lstm.TensorFlowBasicLSTMModel",
        feature_names=["close", "rsi"],
        window_size=5,
        training_config={"epochs": 1},
    )

    assert config["feature_list"] == ["close", "rsi"]
    assert config["feature_names"] == ["close", "rsi"]
    assert config["input_dims"] == [5, 2]
    assert config["output_dims"] == [1]
    assert config["training_config"] == {"epochs": 1}
    assert json.loads((tmp_path / "config.json").read_text()) == config
