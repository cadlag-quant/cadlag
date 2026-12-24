# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""ML model runtime implementations for TensorFlow and PyTorch."""

from __future__ import annotations

import logging
import math
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from cadlag_ce.core.domain import ModelConfigJson, PredictionOutput, SchemaValidationResult
from cadlag_ce.core.exceptions import FrameworkMismatchError
from cadlag_ce.core.protocols import ModelRuntime

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

RUNTIME_MAP: dict[str, type[_BaseModelRuntime]] = {}


def create_model_runtime(framework: str) -> ModelRuntime:
    """Return a framework-specific ModelRuntime instance.

    Raises ValueError for unknown frameworks.
    """
    cls = RUNTIME_MAP.get(framework)
    if cls is None:
        raise ValueError(f"Unsupported ML framework: {framework!r}. Use RuleEngine for rule-based strategies.")
    return cls()


class _BaseModelRuntime(ABC):
    """Shared inference logic for TensorFlow and PyTorch runtimes.

    Not exported; internal base only.
    """

    CAPABILITY_KEY: str = "model_runtime"

    def __init__(self) -> None:
        self._is_loaded: bool = False
        self._model: Any = None
        self._config: ModelConfigJson | None = None
        self._model_version: Any = None

    @property
    def is_loaded(self) -> bool:
        """True after a successful load()."""
        return self._is_loaded

    @property
    def input_signature(self) -> dict[str, Any]:
        """Describes expected input: shape, dtype, feature ordering."""
        if self._config is None:
            return {}
        return {
            "shape": self._config.input_dims,
            "dtype": "float32",
            "feature_list": self._config.feature_list,
        }

    @property
    def output_signature(self) -> dict[str, Any]:
        """Describes model output: output_type, dims, class mapping."""
        if self._config is None:
            return {}
        sig: dict[str, Any] = {
            "output_type": self._config.output_type,
            "dims": self._config.output_dims,
        }
        if self._config.class_mapping is not None:
            sig["class_mapping"] = self._config.class_mapping
        return sig

    def validate_schema(self, feature_schema: dict[str, Any]) -> SchemaValidationResult:
        """Check feature names against config.feature_list."""
        if self._config is None:
            return SchemaValidationResult(
                compatible=False,
                missing_features=[],
                extra_features=[],
            )
        expected = set(self._config.feature_list)
        provided: set[str] = (
            set(feature_schema["columns"]) if "columns" in feature_schema else set(feature_schema.keys())
        )
        missing = list(expected - provided)
        extra = list(provided - expected)
        return SchemaValidationResult(
            compatible=len(missing) == 0,
            missing_features=missing,
            extra_features=extra,
        )

    def _normalize_config(self, model_version: Any) -> ModelConfigJson:
        """Extract and validate ModelConfigJson from a model version artifact."""
        config_dict: dict[str, Any] | None = None

        # Try common attribute patterns
        if hasattr(model_version, "config_json"):
            config_dict = model_version.config_json
        elif isinstance(model_version, dict):
            config_dict = model_version

        if config_dict is None:
            raise ValueError(f"Cannot extract config from model_version: {type(model_version)}")

        # If already a ModelConfigJson, return it
        if isinstance(config_dict, ModelConfigJson):
            return config_dict

        # Parse from dict
        return ModelConfigJson.model_validate(config_dict)

    def _artifact_path(self, model_version: Any) -> Path:
        """Resolve filesystem path to the model artifact file.

        Raises FileNotFoundError when the file does not exist.
        """
        model_path: Path | None = None
        model_file: str | None = None

        if hasattr(model_version, "model_path"):
            model_path = Path(model_version.model_path)
        if hasattr(model_version, "model_file"):
            model_file = model_version.model_file

        # Fallback: config_json may contain model_file
        if model_file is None:
            config = getattr(model_version, "config_json", None) or (
                model_version if isinstance(model_version, dict) else {}
            )
            if isinstance(config, dict):
                model_file = config.get("model_file")
            elif isinstance(config, ModelConfigJson):
                model_file = config.model_file

        if model_path is not None and model_file is not None:
            path = model_path / model_file
        elif model_file is not None:
            path = Path(model_file)
        else:
            raise ValueError("Cannot resolve artifact path: missing model_path and/or model_file")

        if not path.exists():
            raise FileNotFoundError(f"Model artifact not found: {path}")
        return path

    def _ensure_loaded(self) -> ModelConfigJson:
        """Raise ValueError if predict/predict_batch is called before load()."""
        if not self._is_loaded or self._config is None:
            raise ValueError("ModelRuntime.predict() called before load()")
        return self._config

    def _validate_single_input(
        self, features: np.ndarray[Any, np.dtype[Any]] | Sequence[float]
    ) -> np.ndarray[Any, np.dtype[Any]]:
        """Validate and normalize a single inference input.

        Enforces shape (window_size, n_features) or (n_features,) and
        rejects NaN/Inf values.
        """
        arr = np.asarray(features, dtype=np.float32)

        if self._config is None:
            raise ValueError("ModelRuntime.predict() called before load()")

        window_size = self._config.window_size
        n_features = self._config.n_features

        if window_size > 1:
            if arr.shape != (window_size, n_features):
                raise ValueError(f"Input shape {arr.shape} does not match expected {(window_size, n_features)}")
        else:
            if arr.shape != (n_features,):
                raise ValueError(f"Input shape {arr.shape} does not match expected {(n_features,)}")

        if np.isnan(arr).any() or np.isinf(arr).any():
            raise ValueError("Input contains NaN or Inf values")

        return arr

    def _convert_output(self, raw: np.ndarray[Any, np.dtype[Any]]) -> PredictionOutput:
        """Convert raw model output to PredictionOutput per config.output_type."""
        config = self._ensure_loaded()
        output_type = config.output_type
        version_tag = config.version_tag or "unknown"

        if output_type == "classification":
            return self._convert_classification(raw, version_tag)
        if output_type == "regression":
            return self._convert_regression(raw, version_tag)
        if output_type == "multi_output":
            return self._convert_multi_output(raw, version_tag)

        raise ValueError(f"Unsupported output_type: {output_type}")

    def _convert_classification(self, raw: np.ndarray[Any, np.dtype[Any]], version_tag: str) -> PredictionOutput:
        """Convert raw scores to classification PredictionOutput."""
        # raw may be logits or probabilities
        raw = np.asarray(raw)
        if raw.ndim > 1:
            raw = np.squeeze(raw)
        if raw.ndim == 0:
            raw = raw.reshape(1)

        # Check if already probabilities (sum close to 1.0 and all non-negative)
        prob_sum = float(raw.sum())
        is_prob = prob_sum > 0 and abs(prob_sum - 1.0) < 0.01 and (raw >= 0).all()

        if not is_prob:
            # Apply softmax
            exp_raw = np.exp(raw - np.max(raw))
            probs_arr = exp_raw / exp_raw.sum()
        else:
            probs_arr = raw

        prob_sum_after = float(probs_arr.sum())
        if abs(prob_sum_after - 1.0) > 0.01:
            warnings.warn(
                f"Classification probabilities sum to {prob_sum_after:.4f}, expected ~1.0",
                stacklevel=2,
            )

        probabilities = {i: float(p) for i, p in enumerate(probs_arr)}
        predicted_class = int(np.argmax(probs_arr))
        confidence = float(np.max(probs_arr))
        config = self._ensure_loaded()
        metadata: dict[str, Any] | None = None
        if config.class_mapping is not None:
            metadata = {"class_mapping": dict(config.class_mapping)}

        return PredictionOutput(
            output_type="classification",
            predicted_class=predicted_class,
            probabilities=probabilities,
            raw_output=probs_arr,
            confidence=confidence,
            model_version=version_tag,
            metadata=metadata,
        )

    def _convert_regression(self, raw: np.ndarray[Any, np.dtype[Any]], version_tag: str) -> PredictionOutput:
        """Convert raw scalar to regression PredictionOutput."""
        config = self._ensure_loaded()
        expected_len = math.prod(config.output_dims)
        if raw.size != 1 or expected_len != 1:
            raise ValueError(
                f"Regression output must be scalar (size 1), got {raw.size} with output_dims {config.output_dims}"
            )
        value = float(raw.item())
        if config.output_range is not None:
            low, high = config.output_range
            if not low <= value <= high:
                logger.warning(
                    "Regression output %s outside configured range [%s, %s] for %s", value, low, high, version_tag
                )
        return PredictionOutput(
            output_type="regression",
            predicted_value=value,
            raw_output=raw,
            confidence=1.0,
            model_version=version_tag,
        )

    def _convert_multi_output(self, raw: np.ndarray[Any, np.dtype[Any]], version_tag: str) -> PredictionOutput:
        """Convert raw vector to multi_output PredictionOutput."""
        config = self._ensure_loaded()
        expected_len = math.prod(config.output_dims)
        predicted_values = [float(v) for v in raw.flatten()]
        if len(predicted_values) != expected_len:
            raise ValueError(
                f"Multi-output length {len(predicted_values)} does not match "
                f"product of output_dims {config.output_dims} = {expected_len}"
            )
        return PredictionOutput(
            output_type="multi_output",
            predicted_values=predicted_values,
            raw_output=raw,
            confidence=1.0,
            model_version=version_tag,
        )

    def predict_batch(
        self,
        features: np.ndarray[Any, np.dtype[Any]],
        batch_size: int = 32,
    ) -> list[PredictionOutput]:
        """Default loop implementation over predict()."""
        return [self.predict(features[i]) for i in range(len(features))]

    @abstractmethod
    def load(self, model_version: Any, device: str = "cpu") -> None:
        """Load model artifact from disk."""
        ...

    @abstractmethod
    def predict(self, features: np.ndarray[Any, np.dtype[Any]] | Sequence[float]) -> PredictionOutput:
        """Run inference for a single sample."""
        ...


class TensorFlowModelRuntime(_BaseModelRuntime, ModelRuntime):
    """ModelRuntime for TensorFlow/Keras models (.h5 / SavedModel)."""

    CAPABILITY_KEY: str = "model_runtime"

    def load(self, model_version: Any, device: str = "cpu") -> None:
        """Load a TensorFlow model artifact.

        Validates framework=="tensorflow" and resolves artifact path before
        importing tensorflow.
        """
        config = self._normalize_config(model_version)
        if config.framework != "tensorflow":
            raise FrameworkMismatchError(f"Expected framework 'tensorflow', got {config.framework!r}")

        # Resolve path before importing framework
        path = self._artifact_path(model_version)

        import tensorflow as tf

        if device == "cpu":
            with tf.device("/cpu:0"):
                self._model = tf.keras.models.load_model(str(path))
        else:
            self._model = tf.keras.models.load_model(str(path))

        self._config = config
        self._model_version = model_version
        self._is_loaded = True
        logger.info("TensorFlow model loaded", extra={"path": str(path), "device": device})

    def predict(self, features: np.ndarray[Any, np.dtype[Any]] | Sequence[float]) -> PredictionOutput:
        """Run inference and return PredictionOutput."""
        arr = self._validate_single_input(features)
        self._ensure_loaded()

        import tensorflow as tf

        # Add batch dimension
        batch = np.expand_dims(arr, axis=0)

        with tf.device("/cpu:0"):
            raw = self._model.predict(batch, verbose=0)

        # raw shape is (1, ...) — squeeze batch dim
        raw = np.asarray(raw).squeeze(axis=0)
        return self._convert_output(raw)

    def predict_batch(
        self,
        features: np.ndarray[Any, np.dtype[Any]],
        batch_size: int = 32,
    ) -> list[PredictionOutput]:
        """Native TF batch prediction."""
        self._ensure_loaded()

        import tensorflow as tf

        with tf.device("/cpu:0"):
            raw_batch = self._model.predict(features, batch_size=batch_size, verbose=0)

        # raw_batch may be a list of outputs for multi-output models
        if isinstance(raw_batch, list):
            raw_batch = np.stack(raw_batch, axis=-1)

        results = []
        for i in range(len(features)):
            row = np.asarray(raw_batch[i])
            results.append(self._convert_output(row))
        return results


class PyTorchModelRuntime(_BaseModelRuntime, ModelRuntime):
    """ModelRuntime for PyTorch models (.pt / .pth / .ckpt)."""

    CAPABILITY_KEY: str = "model_runtime"

    def load(self, model_version: Any, device: str = "cpu") -> None:
        """Load a PyTorch model artifact.

        Validates framework=="pytorch" and resolves artifact path before
        importing torch. Accepts a serialized module or checkpoint dict
        containing a model object. State-dict-only checkpoints raise ValueError.
        """
        config = self._normalize_config(model_version)
        if config.framework != "pytorch":
            raise FrameworkMismatchError(f"Expected framework 'pytorch', got {config.framework!r}")

        # Resolve path before importing framework
        path = self._artifact_path(model_version)

        import torch

        self._device = torch.device(device if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(path, map_location=self._device, weights_only=False)

        if isinstance(checkpoint, dict):
            # If the dict contains a model object under a known key, use it
            model_candidate = checkpoint.get("model")
            if model_candidate is not None and (callable(model_candidate) or hasattr(model_candidate, "forward")):
                self._model = model_candidate
            else:
                # State-dict-only checkpoint — cannot reconstruct without model class
                raise ValueError(
                    "State-dict-only checkpoints are not supported without "
                    "constructor metadata. Use a serialized model object or "
                    "a checkpoint containing the full model."
                )
        elif callable(checkpoint) or hasattr(checkpoint, "forward"):
            self._model = checkpoint
        else:
            raise ValueError(f"Unexpected checkpoint type: {type(checkpoint)}")

        self._model.to(self._device)
        self._model.eval()
        self._config = config
        self._model_version = model_version
        self._is_loaded = True
        logger.info("PyTorch model loaded", extra={"path": str(path), "device": str(self._device)})

    def predict(self, features: np.ndarray[Any, np.dtype[Any]] | Sequence[float]) -> PredictionOutput:
        """Run inference and return PredictionOutput."""
        arr = self._validate_single_input(features)
        self._ensure_loaded()

        import torch

        x = torch.tensor(arr, dtype=torch.float32).unsqueeze(0)
        x = self._ensure_torch_sequence_batch(x).to(self._device)

        with torch.no_grad():
            raw = self._model(x)

        raw = raw.squeeze(0).cpu().numpy()
        return self._convert_output(raw)

    def predict_batch(
        self,
        features: np.ndarray[Any, np.dtype[Any]],
        batch_size: int = 32,
    ) -> list[PredictionOutput]:
        """Native PyTorch batch prediction."""
        self._ensure_loaded()

        import torch

        results: list[PredictionOutput] = []
        with torch.no_grad():
            for start in range(0, len(features), batch_size):
                batch = torch.tensor(
                    features[start : start + batch_size],
                    dtype=torch.float32,
                )
                batch = self._ensure_torch_sequence_batch(batch).to(self._device)
                raw_batch = self._model(batch)
                for i in range(len(batch)):
                    row = raw_batch[i].cpu().numpy()
                    results.append(self._convert_output(row))
        return results

    def _ensure_torch_sequence_batch(self, batch: Any) -> Any:
        config = self._ensure_loaded()
        if config.window_size == 1 and len(getattr(batch, "shape", ())) == 2:
            return batch.unsqueeze(1)
        return batch


# Register runtimes in the factory map
RUNTIME_MAP["tensorflow"] = TensorFlowModelRuntime
RUNTIME_MAP["pytorch"] = PyTorchModelRuntime
