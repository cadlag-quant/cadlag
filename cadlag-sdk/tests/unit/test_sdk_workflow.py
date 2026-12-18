# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for common SDK workflow chaining."""

from __future__ import annotations

from typing import Any

import httpx

from cadlag_sdk.client import CadlagClient
from cadlag_sdk.client._transport import SyncTransport
from cadlag_sdk.client.config import ClientConfig
from cadlag_sdk.client.models import BacktestResultResponse

CallRecord = tuple[str, str, dict[str, Any]]


class QueueTransport(SyncTransport):
    def __init__(self, payloads: list[Any]) -> None:
        self.payloads = payloads
        self.calls: list[CallRecord] = []

    def request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        self.calls.append((method, path, kwargs))
        return httpx.Response(200, json=self.payloads.pop(0))


def _strategy_payload() -> dict[str, object]:
    return {
        "id": "strategy-1",
        "strategy_name": "momentum",
        "version_tag": "v1",
        "model_versions": ["model-1"],
        "status": "DRAFT",
        "symbol": "EURUSD",
        "timeframes": [60],
        "data_source_requirements": [],
        "adapter_class": "MomentumStrategy",
        "initial_cash": 10000.0,
    }


def _backtest_payload() -> dict[str, object]:
    return {
        "run_id": "11111111-1111-1111-1111-111111111111",
        "mode": "single",
        "promotion_grade": True,
        "total_pnl": 250.0,
        "sharpe_ratio": 1.4,
        "max_drawdown": 0.08,
        "profit_factor": 1.8,
        "win_rate": 0.57,
        "total_trades": 42,
        "initial_cash": 10000.0,
        "symbol": "EURUSD",
        "interval": "1h",
        "start_date": "2026-01-01T00:00:00Z",
        "end_date": "2026-01-31T00:00:00Z",
        "use_platform_portfolio": True,
        "bindings": {"strategy_version_id": "strategy-1"},
        "source_providers": ["questdb"],
        "created_at": "2026-02-01T00:00:00Z",
        "duration_seconds": 3.5,
    }


def _pipeline_payload() -> dict[str, object]:
    return {
        "id": "22222222-2222-2222-2222-222222222222",
        "pipeline_type": "training",
        "status": "QUEUED",
        "created_by": "sdk-test",
    }


def _deployment_payload() -> dict[str, object]:
    return {
        "id": "deployment-1",
        "mode": "paper",
        "status": "STARTING",
        "deployment_type": "single",
        "chain_count": 1,
        "chains": [{"chain_id": "chain-a", "strategy_version_id": "strategy-1", "status": "STARTING"}],
    }


def test_sdk_workflow_uses_one_root_transport() -> None:
    transport = QueueTransport([_strategy_payload(), _backtest_payload(), _pipeline_payload(), _deployment_payload()])
    client = CadlagClient(config=ClientConfig())
    client_any: Any = client
    client_any._transport = transport

    label = {
        "name": "next_return",
        "builder": "cadlag_sdk.labels:ForwardReturn",
        "params": {"source": "close", "bars_ahead": 1, "method": "simple", "name": "next_return"},
    }
    strategy = client.strategies.register(strategy_name="momentum", version_tag="v1")
    backtest = client.backtest.run(strategy_version_id=strategy.id, symbol="EURUSD")
    training_run = client.pipeline.start_training(strategy_version_id=strategy.id, label=label)
    deployment = client.deployments.create(strategy_version_id=strategy.id, mode="paper")

    assert strategy.id == "strategy-1"
    assert isinstance(backtest, BacktestResultResponse)
    assert backtest.total_pnl == 250.0
    assert training_run.pipeline_type == "training"
    assert deployment.chains[0].chain_id == "chain-a"
    assert transport.calls == [
        ("POST", "/api/v1/strategies/", {"json": {"strategy_name": "momentum", "version_tag": "v1"}}),
        ("POST", "/api/v1/backtest/run", {"json": {"strategy_version_id": "strategy-1", "symbol": "EURUSD"}}),
        ("POST", "/api/v1/pipeline/training", {"json": {"strategy_version_id": "strategy-1", "label": label}}),
        ("POST", "/api/v1/deployments/", {"json": {"strategy_version_id": "strategy-1", "mode": "paper"}}),
    ]
