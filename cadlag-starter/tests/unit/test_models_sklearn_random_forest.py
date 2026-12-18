# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the sklearn Starter random forest model."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from cadlag_sdk.models.base import BaseModel
from cadlag_starter.models.sklearn.random_forest import SklearnRandomForestModel


def test_random_forest_extends_base_model() -> None:
    assert issubclass(SklearnRandomForestModel, BaseModel)


def test_random_forest_fit_save_load_predict_round_trip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("sklearn")
    joblib = pytest.importorskip("joblib")

    features = np.arange(40, dtype=np.float32).reshape(20, 2)
    target = features[:, 0] * 0.2 + features[:, 1] * 0.1
    wrapper = SklearnRandomForestModel(feature_names=["close", "rsi"])
    wrapper.fit(features, target)
    model_path = tmp_path / "model.joblib"
    joblib.dump(wrapper._model, model_path)

    loaded = SklearnRandomForestModel(feature_names=["close", "rsi"])
    loaded.load(model_path)
    predictions = loaded.predict_batch(features[:4])

    assert predictions.shape == (4, 1)
    assert np.isfinite(predictions).all()
    assert loaded.get_model_info()["framework"] == "sklearn"


def test_missing_optional_extra_errors_are_clear(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real_import_module = importlib.import_module

    def fake_import_module(name: str, package: str | None = None):  # type: ignore[no-untyped-def]
        if name == "sklearn.ensemble":
            raise ModuleNotFoundError(name)
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import_module)

    with pytest.raises(ImportError, match=r"cadlag-starter\[sklearn\]"):
        SklearnRandomForestModel().build_model()
