# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Small PyTorch LSTM regression model for public demos."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from cadlag_sdk.models.base import BaseModel

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence


def _import_torch() -> Any:
    try:
        import torch
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on optional environment
        raise ImportError("PyTorch support requires installing cadlag-starter[pytorch].") from exc
    return torch


def _normalize_dims(output_dims: int | Sequence[int]) -> list[int]:
    if isinstance(output_dims, int):
        return [output_dims]
    dims = [int(value) for value in output_dims]
    if not dims or any(value <= 0 for value in dims):
        raise ValueError("output_dims must contain positive integers")
    return dims


class _TorchLSTMNetwork:
    """Pickle-friendly callable wrapper around real torch LSTM modules."""

    def __init__(self, input_size: int, output_size: int, hidden_size: int = 8) -> None:
        torch = _import_torch()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.lstm = torch.nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.head = torch.nn.Linear(hidden_size, output_size)

    def __call__(self, batch: Any) -> Any:
        output, _ = self.lstm(batch)
        return self.head(output[:, -1, :])

    def parameters(self) -> Iterable[Any]:
        return [*self.lstm.parameters(), *self.head.parameters()]

    def to(self, device: Any) -> _TorchLSTMNetwork:
        self.lstm.to(device)
        self.head.to(device)
        return self

    def train(self) -> _TorchLSTMNetwork:
        self.lstm.train()
        self.head.train()
        return self

    def eval(self) -> _TorchLSTMNetwork:
        self.lstm.eval()
        self.head.eval()
        return self


class PyTorchBasicLSTMModel(BaseModel):
    """Minimal PyTorch LSTM wrapper implementing the SDK model contract."""

    def __init__(self, feature_names: Sequence[str] | None = None) -> None:
        self._module: Any | None = None
        self._feature_names = list(feature_names or [])
        self._input_dims: list[int] = []
        self._output_dims: list[int] = [1]
        self._output_type = "regression"
        self._device = "cpu"

    def build_model(self, input_dims: Sequence[int], output_dims: int | Sequence[int] = 1) -> Any:
        """Build a tiny LSTM regression module backed by torch layers."""
        dims = [int(value) for value in input_dims]
        if len(dims) != 2 or any(value <= 0 for value in dims):
            raise ValueError("input_dims must be [window_size, n_features]")
        self._input_dims = dims
        self._output_dims = _normalize_dims(output_dims)
        self._module = _TorchLSTMNetwork(input_size=dims[1], output_size=math.prod(self._output_dims))
        return self._module

    def load(self, path: str | Path) -> None:
        """Load a runtime-compatible PyTorch model file or artifact directory."""
        artifact_path = Path(path)
        config: dict[str, Any] = {}
        if artifact_path.is_dir():
            config_path = artifact_path / "config.json"
            if config_path.exists():
                config = json.loads(config_path.read_text())
            model_path = artifact_path / str(config.get("model_file") or "model.pt")
        else:
            model_path = artifact_path

        if not model_path.exists():
            raise FileNotFoundError(f"PyTorch model artifact not found: {model_path}")

        torch = _import_torch()
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        if isinstance(checkpoint, dict):
            config.update(checkpoint.get("config") or {})
            module = checkpoint.get("model")
        else:
            module = checkpoint
        if module is None or not (callable(module) or hasattr(module, "forward")):
            raise ValueError("PyTorch checkpoint must contain a callable model under the 'model' key")

        self._module = module
        self._module.eval()
        self._feature_names = list(config.get("feature_names") or config.get("feature_list") or self._feature_names)
        self._input_dims = [int(value) for value in config.get("input_dims", self._input_dims)]
        self._output_dims = [int(value) for value in config.get("output_dims", self._output_dims)]
        self._output_type = str(config.get("output_type", self._output_type))

    def predict(self, data: Any) -> npt.NDArray[np.float32]:
        """Run inference for a single sequence window."""
        batch = self._as_sequence_batch(data)
        return self.predict_batch(batch[:1], batch_size=1)

    def predict_batch(self, data: Any, batch_size: int = 32) -> npt.NDArray[np.float32]:
        """Run native PyTorch batch inference."""
        if self._module is None:
            raise ValueError("PyTorchBasicLSTMModel must be built or loaded before prediction")
        torch = _import_torch()
        batch = self._as_sequence_batch(data)
        outputs: list[npt.NDArray[np.float32]] = []
        self._module.eval()
        with torch.no_grad():
            for start in range(0, len(batch), batch_size):
                tensor = torch.tensor(batch[start : start + batch_size], dtype=torch.float32)
                raw = self._module(tensor).detach().cpu().numpy()
                outputs.append(np.asarray(raw, dtype=np.float32))
        return np.concatenate(outputs, axis=0)

    def get_model_info(self) -> dict[str, Any]:
        """Return SDK model metadata."""
        return {
            "name": "pytorch_basic_lstm",
            "framework": "pytorch",
            "feature_names": list(self._feature_names),
            "input_dims": list(self._input_dims),
            "output_dims": list(self._output_dims),
            "output_type": self._output_type,
        }

    def _as_sequence_batch(self, data: Any) -> npt.NDArray[np.float32]:
        array = np.asarray(data, dtype=np.float32)
        if array.ndim == 2:
            return array.reshape((1, *array.shape))
        if array.ndim == 3:
            return array
        raise ValueError("PyTorchBasicLSTMModel expects a 2D window or 3D batch")


__all__ = ["PyTorchBasicLSTMModel"]
