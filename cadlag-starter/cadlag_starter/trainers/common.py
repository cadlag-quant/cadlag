# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Shared helpers for Cadlag Starter trainer modules."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from cadlag_sdk.labels import sample_window_ends

if TYPE_CHECKING:
    from collections.abc import Sequence


def frame_to_supervised_windows(
    data: Any,
    *,
    feature_columns: Sequence[str],
    label_columns: Sequence[str],
    window_size: int,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Convert a joined features-and-labels frame into sample-aligned sequence windows and targets.

    Windows end only at rows returned by :func:`cadlag_sdk.labels.sample_window_ends`,
    keeping non-sample rows in *data* available as window input context.
    Returns ``(X, y)`` with ``y`` of shape ``(n_samples, len(label_columns))``.
    """
    if window_size < 1:
        raise ValueError("window_size must be at least 1")
    if isinstance(feature_columns, str) or not feature_columns:
        raise ValueError("feature_columns must not be empty")
    if isinstance(label_columns, str):
        raise ValueError("label_columns must be a sequence of column names, not a string")
    labels = [str(column) for column in label_columns]
    if not labels:
        raise ValueError("label_columns must not be empty")

    frame = _to_pandas(data)
    feature_list = [str(column) for column in feature_columns]
    missing = [column for column in [*feature_list, *labels] if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if len(frame) < window_size:
        raise ValueError("data must contain at least window_size rows")

    end_rows = sample_window_ends(frame, labels, window_size)
    if len(end_rows) == 0:
        raise ValueError(f"No window of window_size={window_size} ends on a sample row")

    features = frame.loc[:, feature_list].to_numpy(dtype=np.float32)
    targets = frame.loc[:, labels].to_numpy(dtype=np.float32)
    windows = [features[int(end) - window_size + 1 : int(end) + 1] for end in end_rows]
    return np.stack(windows).astype(np.float32), targets[end_rows].reshape(-1, len(labels)).astype(np.float32)


def write_model_config_json(
    artifact_dir: str | Path,
    *,
    model_name: str,
    version_tag: str,
    framework: str,
    model_file: str,
    model_class: str,
    feature_names: Sequence[str],
    window_size: int,
    output_type: str = "regression",
    output_dims: Sequence[int] | None = None,
    training_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write and return the model config consumed by Cadlag runtimes."""
    if window_size < 1:
        raise ValueError("window_size must be at least 1")
    feature_list = [str(name) for name in feature_names]
    if not feature_list:
        raise ValueError("feature_names must not be empty")
    normalized_output_dims = [int(value) for value in (output_dims or [1])]
    if output_type == "regression" and normalized_output_dims != [1]:
        raise ValueError("regression output_dims must be [1]")

    training = dict(training_config or {})
    config: dict[str, Any] = {
        "model_name": model_name,
        "version_tag": version_tag,
        "framework": framework,
        "model_file": model_file,
        "model_class": model_class,
        "feature_list": feature_list,
        "feature_names": feature_list,
        "window_size": window_size,
        "n_features": len(feature_list),
        "input_dims": [window_size, len(feature_list)],
        "output_type": output_type,
        "output_dims": normalized_output_dims,
        "training_config": training,
        "extras": {"training_config": training},
    }
    output_path = Path(artifact_dir) / "config.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(config, indent=2, sort_keys=True))
    return config


def _to_pandas(data: Any) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if hasattr(data, "to_pandas"):
        return data.to_pandas()
    return pd.DataFrame(data)


__all__ = ["frame_to_supervised_windows", "write_model_config_json"]
