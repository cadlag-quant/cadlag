# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Live SDK acceptance tests for the public Starter ML flow."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from cadlag_sdk import CadlagClient
from cadlag_sdk.client.config import ClientConfig
from cadlag_sdk.client.exceptions import ConnectionError as SDKConnectionError
from cadlag_sdk.client.exceptions import TimeoutError as SDKTimeoutError
from tests.acceptance.scenarios import full_ml_flow
from tests.acceptance.scenarios.full_ml_flow import (
    AcceptanceScenarioConfig,
    AcceptanceScenarioResult,
    build_full_ml_flow_route_plan,
    run_full_ml_flow,
)

pytestmark = pytest.mark.acceptance


@pytest.fixture(scope="module")
def live_flow_result(acceptance_base_url: str) -> AcceptanceScenarioResult:
    if not acceptance_base_url:
        pytest.skip("Set CADLAG_ACCEPTANCE_BASE_URL to run acceptance tests against a platform API")
    config = AcceptanceScenarioConfig(base_url=acceptance_base_url, timeout_seconds=300.0)
    client_config = ClientConfig(base_url=acceptance_base_url, max_retries=0, read_timeout=300.0)
    with CadlagClient(config=client_config) as client:
        try:
            client.health()
        except (SDKConnectionError, SDKTimeoutError) as exc:
            pytest.skip(f"acceptance API is not reachable: {exc}")
        return run_full_ml_flow(client, config)


def test_full_ml_flow_executes_against_dev_api(live_flow_result: AcceptanceScenarioResult) -> None:
    assert live_flow_result.succeeded
    step_names = {step.step_name for step in live_flow_result.steps}
    assert "prepare_market_data" in step_names
    assert "create_paper_deployment" in step_names
    assert "stop_paper_deployment" in step_names


def test_full_ml_flow_records_required_artifact_ids(live_flow_result: AcceptanceScenarioResult) -> None:
    required_artifacts = {
        "dataset_id",
        "dataset_version_id",
        "feature_set_definition_id",
        "feature_set_version_id",
        "risk_profile_id",
        "tensorflow_model_version_id",
        "tensorflow_strategy_id",
        "tensorflow_validation_report_id",
        "pytorch_model_version_id",
        "pytorch_strategy_id",
        "pytorch_validation_report_id",
        "deployment_id",
        "session_id",
    }
    missing_artifacts = sorted(required_artifacts - set(live_flow_result.artifact_ids))
    assert missing_artifacts == []
    assert all(live_flow_result.artifact_ids[name] for name in required_artifacts)


def test_full_ml_flow_live_steps_cover_route_plan(live_flow_result: AcceptanceScenarioResult) -> None:
    planned_calls = {step.sdk_call for step in build_full_ml_flow_route_plan(live_flow_result.config)}
    observed_calls = {step.sdk_call for step in live_flow_result.steps}

    assert planned_calls <= observed_calls


def test_full_ml_flow_uses_only_cadlag_sdk_client() -> None:
    scenario_path = Path(full_ml_flow.__file__)
    tree = ast.parse(scenario_path.read_text(encoding="utf-8"))
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_modules.add(node.module.partition(".")[0])

    blocked_modules = {
        "fastapi",
        "httpx",
        "requests",
        "asyncpg",
        "cadlag" + "_ce",
    }
    assert "cadlag_sdk" in imported_modules
    assert imported_modules.isdisjoint(blocked_modules)
