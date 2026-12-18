# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for Group 2 SDK base ABCs.

Each ABC is tested by subclassing it with a minimal concrete implementation
and verifying the interface contract.
"""

from __future__ import annotations

import pathlib
from typing import Any

import numpy as np
import pytest

from cadlag_sdk.losses.base import BaseLoss
from cadlag_sdk.models.base import BaseModel
from cadlag_sdk.strategies.base import BaseStrategy
from cadlag_sdk.trainers.base import ArtifactManifest, BaseTrainer, TrainingResult

# ---------------------------------------------------------------------------
# Minimal concrete implementations for contract testing
# ---------------------------------------------------------------------------


class _ConcreteModel(BaseModel):
    def load(self, path: str | pathlib.Path) -> None:
        self._loaded = True

    def predict(self, data: Any) -> np.ndarray:
        return np.zeros((1, 3))

    def predict_batch(self, data: Any, batch_size: int = 32) -> np.ndarray:
        return np.zeros((len(data), 3))  # type: ignore[arg-type]

    def get_model_info(self) -> dict[str, Any]:
        return {"framework": "test", "feature_names": ["f1"], "output_dims": [3]}


class _ConcreteStrategy(BaseStrategy):
    def on_prediction(self, prediction: Any, bar: Any, positions: list[Any], portfolio: Any) -> list[Any]:
        return ["intent"]

    @classmethod
    def get_default_params(cls) -> dict[str, Any]:
        return {"threshold": 0.6}

    @classmethod
    def get_strategy_info(cls) -> dict[str, Any]:
        return {"name": "TestStrategy", "version": "1.0", "description": "Unit test"}

    @classmethod
    def validate_params(cls, params: dict[str, Any]) -> bool:
        return "threshold" in params


class _ConcreteLoss(BaseLoss):
    def compute(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        return float(np.mean((predictions - targets) ** 2))

    def get_name(self) -> str:
        return "mse"


class _ConcreteTrainer(BaseTrainer):
    def configure(self, config: dict[str, Any]) -> None:
        self._config = config

    def build_model(self) -> None:
        self._built = True

    def fit(
        self,
        train_data: Any,
        val_data: Any,
        callbacks: list[Any] | None = None,
    ) -> TrainingResult:
        return TrainingResult(
            epochs_completed=1,
            final_train_loss=0.1,
            final_val_loss=0.2,
            best_epoch=0,
            best_val_loss=0.2,
            history={"loss": [0.1], "val_loss": [0.2]},
            duration_seconds=0.01,
        )

    def save(self, artifact_dir: str) -> ArtifactManifest:
        return ArtifactManifest(
            filename="model.pt",
            framework="pytorch",
            output_dims=[3],
            feature_names=["f1"],
            config_json={},
        )

    def load(self, artifact_dir: str) -> None:
        self._artifact_dir = artifact_dir


# ---------------------------------------------------------------------------
# BaseModel tests
# ---------------------------------------------------------------------------


def test_model_cannot_instantiate_abc() -> None:
    with pytest.raises(TypeError):
        BaseModel()  # type: ignore[abstract]


def test_model_load() -> None:
    m = _ConcreteModel()
    m.load("/tmp/model")
    assert m._loaded is True  # type: ignore[attr-defined]


def test_model_predict_shape() -> None:
    m = _ConcreteModel()
    out = m.predict(np.zeros((5, 10)))
    assert out.shape == (1, 3)


def test_model_predict_batch_shape() -> None:
    m = _ConcreteModel()
    data = list(range(8))
    out = m.predict_batch(data, batch_size=4)
    assert out.shape == (8, 3)


def test_model_get_model_info_keys() -> None:
    m = _ConcreteModel()
    info = m.get_model_info()
    assert "framework" in info
    assert "feature_names" in info
    assert "output_dims" in info


# ---------------------------------------------------------------------------
# BaseStrategy tests
# ---------------------------------------------------------------------------


def test_strategy_cannot_instantiate_abc() -> None:
    with pytest.raises(TypeError):
        BaseStrategy()  # type: ignore[abstract]


def test_strategy_on_prediction() -> None:
    s = _ConcreteStrategy()
    result = s.on_prediction(object(), object(), [], object())
    assert result == ["intent"]


def test_strategy_default_on_rule_signal_returns_empty() -> None:
    s = _ConcreteStrategy()
    assert s.on_rule_signal(object(), object(), [], object()) == []


def test_strategy_default_on_bar_without_prediction_returns_empty() -> None:
    s = _ConcreteStrategy()
    assert s.on_bar_without_prediction(object(), [], object()) == []


def test_strategy_default_get_optimizable_params_returns_empty_dict() -> None:
    assert _ConcreteStrategy.get_optimizable_params() == {}


def test_strategy_get_default_params() -> None:
    assert "threshold" in _ConcreteStrategy.get_default_params()


def test_strategy_validate_params_valid() -> None:
    assert _ConcreteStrategy.validate_params({"threshold": 0.5}) is True


def test_strategy_validate_params_invalid() -> None:
    assert _ConcreteStrategy.validate_params({}) is False


def test_strategy_get_strategy_info_keys() -> None:
    info = _ConcreteStrategy.get_strategy_info()
    assert "name" in info and "version" in info


# ---------------------------------------------------------------------------
# BaseLoss tests
# ---------------------------------------------------------------------------


def test_loss_cannot_instantiate_abc() -> None:
    with pytest.raises(TypeError):
        BaseLoss()  # type: ignore[abstract]


def test_loss_compute_mse() -> None:
    loss = _ConcreteLoss()
    preds = np.array([1.0, 2.0])
    targets = np.array([1.0, 2.0])
    assert loss.compute(preds, targets) == pytest.approx(0.0)


def test_loss_compute_non_zero() -> None:
    loss = _ConcreteLoss()
    preds = np.array([0.0])
    targets = np.array([1.0])
    assert loss.compute(preds, targets) == pytest.approx(1.0)


def test_loss_get_name() -> None:
    assert _ConcreteLoss().get_name() == "mse"


# ---------------------------------------------------------------------------
# BaseTrainer tests
# ---------------------------------------------------------------------------


def test_trainer_cannot_instantiate_abc() -> None:
    with pytest.raises(TypeError):
        BaseTrainer()  # type: ignore[abstract]


def test_trainer_configure_and_build() -> None:
    t = _ConcreteTrainer()
    t.configure({"epochs": 10})
    t.build_model()
    assert t._config == {"epochs": 10}  # type: ignore[attr-defined]
    assert t._built is True  # type: ignore[attr-defined]


def test_trainer_fit_returns_training_result() -> None:
    t = _ConcreteTrainer()
    t.configure({})
    t.build_model()
    result = t.fit([], [])
    assert isinstance(result, TrainingResult)
    assert result.epochs_completed == 1


def test_trainer_save_returns_artifact_manifest() -> None:
    t = _ConcreteTrainer()
    t.configure({})
    t.build_model()
    manifest = t.save("/tmp/artifacts")
    assert isinstance(manifest, ArtifactManifest)
    assert manifest.framework == "pytorch"


def test_trainer_load() -> None:
    t = _ConcreteTrainer()
    t.load("/tmp/artifacts")
    assert t._artifact_dir == "/tmp/artifacts"  # type: ignore[attr-defined]


def test_trainer_evaluate_default_returns_empty_dict() -> None:
    t = _ConcreteTrainer()
    assert t.evaluate([]) == {}


def test_trainer_load_checkpoint_delegates_to_load() -> None:
    t = _ConcreteTrainer()
    t.load_checkpoint("/tmp/ckpt")
    assert t._artifact_dir == "/tmp/ckpt"  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# TrainingResult / ArtifactManifest dataclass tests
# ---------------------------------------------------------------------------


def test_training_result_field_access() -> None:
    r = TrainingResult(
        epochs_completed=5,
        final_train_loss=0.3,
        final_val_loss=0.4,
        best_epoch=3,
        best_val_loss=0.35,
        history={"loss": [0.5, 0.4, 0.3]},
        duration_seconds=12.5,
    )
    assert r.best_epoch == 3


def test_artifact_manifest_extra_files_default_none() -> None:
    m = ArtifactManifest(
        filename="m.h5",
        framework="tensorflow",
        output_dims=[2],
        feature_names=["a"],
        config_json={},
    )
    assert m.extra_files is None
