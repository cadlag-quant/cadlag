# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Route-plan tests for the SDK-driven ML acceptance flow."""

from __future__ import annotations

import pytest

from tests.acceptance.scenarios.full_ml_flow import (
    ACCEPTANCE_BASE_URL_ENV,
    AcceptanceScenarioConfig,
    FullMlFlowScenario,
    build_full_ml_flow_route_plan,
    describe_public_starter_assets,
    load_acceptance_config,
)

pytestmark = pytest.mark.acceptance


def test_route_plan_covers_sdk_driven_ml_flow() -> None:
    steps = build_full_ml_flow_route_plan(AcceptanceScenarioConfig(base_url="http://localhost:8000"))
    calls = {(step.client, step.method) for step in steps}
    clients = {step.client for step in steps}

    required_calls = {
        ("client", "health"),
        ("data", "ingest"),
        ("data", "query_ohlcv"),
        ("data", "get_catalog"),
        ("datasets", "freeze"),
        ("datasets", "resolve_version"),
        ("feature_sets", "register"),
        ("feature_sets", "resolve_version"),
        ("pipeline", "start_training"),
        ("pipeline", "get_run"),
        ("models", "get"),
        ("strategies", "register"),
        ("strategies", "update_status"),
        ("validation", "register_report"),
        ("validation", "get_promotion_eligibility"),
        ("backtest", "run"),
        ("backtest", "get_result"),
        ("backtest", "list_results"),
        ("deployments", "create"),
        ("deployments", "get"),
        ("deployments", "list"),
        ("deployments", "stop"),
        ("live", "list_sessions"),
        ("live", "get_session"),
        ("live", "get_metrics"),
        ("live", "get_orders"),
        ("live", "get_fills"),
        ("live", "get_positions"),
        ("risk", "list_profiles"),
        ("risk", "create_profile"),
        ("audit", "query"),
    }
    required_clients = {
        "client",
        "data",
        "datasets",
        "feature_sets",
        "pipeline",
        "models",
        "strategies",
        "validation",
        "backtest",
        "deployments",
        "live",
        "risk",
        "audit",
    }

    assert required_calls <= calls
    assert {("datasets", "register"), ("feature_sets", "create_version"), ("models", "register")}.isdisjoint(calls)
    assert required_clients <= clients
    assert steps[0].sdk_call == "client.health"
    assert all(step.api_path.startswith("/api/v1/") for step in steps)
    assert any("tensorflow_model_version_tag" in step.produces for step in steps)
    assert any("pytorch_model_version_tag" in step.produces for step in steps)


def test_route_plan_uses_public_starter_assets() -> None:
    assets = describe_public_starter_assets()
    plan_assets = {asset for step in build_full_ml_flow_route_plan() for asset in step.starter_assets}

    assert assets["data"] == ("sample_ohlcv",)
    assert assets["feature_recipes"] == ("sma_rsi",)
    assert {"pytorch", "sklearn", "tensorflow"} <= set(assets["model_frameworks"])
    assert {"pytorch_basic_lstm", "sklearn_random_forest", "tensorflow_basic_lstm"} <= set(assets["models"])
    assert {"sma_crossover", "threshold_ml"} <= set(assets["strategies"])
    assert {"pytorch_basic", "tensorflow_basic"} <= set(assets["trainers"])
    assert {
        "sample_ohlcv",
        "sma_rsi",
        "sma_crossover",
        "tensorflow_basic_lstm",
        "tensorflow_basic",
        "threshold_ml:tensorflow",
        "pytorch_basic_lstm",
        "pytorch_basic",
        "threshold_ml:pytorch",
    } <= plan_assets


def test_config_requires_real_api_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ACCEPTANCE_BASE_URL_ENV, raising=False)

    with pytest.raises(ValueError, match=ACCEPTANCE_BASE_URL_ENV):
        load_acceptance_config()

    config = load_acceptance_config(base_url="http://localhost:8000/")

    assert config.base_url == "http://localhost:8000"
    assert config.frameworks == ("tensorflow", "pytorch")


def test_training_payload_passes_a_label() -> None:
    scenario = FullMlFlowScenario(
        client=object(),  # type: ignore[arg-type]
        config=AcceptanceScenarioConfig(base_url="http://localhost:8000"),
    )
    scenario.artifact_ids.update(
        {
            "feature_set_definition_id": "fsd-1",
            "dataset_id": "ds-1",
            "dataset_version_id": "dv-1",
        }
    )
    expected_label = {
        "name": "starter_acceptance_next_return",
        "builder": "cadlag_sdk.labels:ForwardReturn",
        "params": {"source": "close", "bars_ahead": 1, "method": "simple", "name": "next_return"},
    }

    for framework in ("tensorflow", "pytorch"):
        payload = scenario._training_payload(framework)
        assert payload["label"] == expected_label


def test_training_payload_names_every_training_default() -> None:
    scenario = FullMlFlowScenario(
        client=object(),  # type: ignore[arg-type]
        config=AcceptanceScenarioConfig(base_url="http://localhost:8000"),
    )
    scenario.artifact_ids.update(
        {
            "feature_set_definition_id": "fsd-1",
            "dataset_id": "ds-1",
            "dataset_version_id": "dv-1",
        }
    )

    for framework in ("tensorflow", "pytorch"):
        payload = scenario._training_payload(framework)
        hyperparameters = payload["hyperparameters"]
        # A key left out, or sent as None, is a default the platform fills and reports as a run warning.
        for key in ("epochs", "batch_size", "learning_rate", "window_size", "device"):
            assert hyperparameters.get(key) is not None, key
        assert hyperparameters.get("feature_list") or hyperparameters.get("feature_columns")
        assert payload["label_check_rows"] >= 2
