# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for SDK module clients."""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import httpx
import pytest

from cadlag_sdk.client import AsyncCadlagClient, CadlagClient
from cadlag_sdk.client._transport import AsyncTransport, SyncTransport, _build_timeout
from cadlag_sdk.client.config import ClientConfig
from cadlag_sdk.client.exceptions import CadlagError, ConflictError, NotFoundError, ValidationError
from cadlag_sdk.client.models.data import IngestResultResponse
from cadlag_sdk.client.models.label_sets import LabelVerifyColumnResponse, LabelVerifyResponse
from cadlag_sdk.client.models.pipeline import PipelineRunResponse
from cadlag_sdk.client.modules import (
    AsyncAuditClient,
    AsyncBacktestClient,
    AsyncConfigClient,
    AsyncDataClient,
    AsyncDatasetsClient,
    AsyncDeploymentsClient,
    AsyncExperimentsClient,
    AsyncFeatureSetsClient,
    AsyncLabelSetsClient,
    AsyncLiveClient,
    AsyncModelsClient,
    AsyncPipelineClient,
    AsyncRiskClient,
    AsyncStrategiesClient,
    AsyncValidationClient,
    AuditClient,
    BacktestClient,
    ConfigClient,
    DataClient,
    DatasetsClient,
    DeploymentsClient,
    ExperimentsClient,
    FeatureSetsClient,
    LabelSetsClient,
    LiveClient,
    ModelsClient,
    PipelineClient,
    RiskClient,
    StrategiesClient,
    ValidationClient,
)

CallRecord = tuple[str, str, dict[str, Any]]
MethodCase = tuple[str, type[Any], Any, Callable[[Any], Any], CallRecord, Callable[[Any], Any], Any]

ASYNC_CLIENT_TYPES_BY_SYNC: Mapping[type[Any], type[Any]] = {
    AuditClient: AsyncAuditClient,
    BacktestClient: AsyncBacktestClient,
    ConfigClient: AsyncConfigClient,
    DataClient: AsyncDataClient,
    DatasetsClient: AsyncDatasetsClient,
    DeploymentsClient: AsyncDeploymentsClient,
    ExperimentsClient: AsyncExperimentsClient,
    FeatureSetsClient: AsyncFeatureSetsClient,
    LabelSetsClient: AsyncLabelSetsClient,
    LiveClient: AsyncLiveClient,
    ModelsClient: AsyncModelsClient,
    PipelineClient: AsyncPipelineClient,
    RiskClient: AsyncRiskClient,
    StrategiesClient: AsyncStrategiesClient,
    ValidationClient: AsyncValidationClient,
}


class RecordingSyncTransport(SyncTransport):
    def __init__(self, payload: Any) -> None:
        self.payload = payload
        self.calls: list[CallRecord] = []

    def request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        self.calls.append((method, path, kwargs))
        return httpx.Response(200, json=self.payload)


class RecordingAsyncTransport(AsyncTransport):
    def __init__(self, payload: Any) -> None:
        self.payload = payload
        self.calls: list[CallRecord] = []

    async def request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        self.calls.append((method, path, kwargs))
        return httpx.Response(200, json=self.payload)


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


def _strategy_bindings_payload() -> dict[str, object]:
    return {
        "strategy_version_id": "strategy-1",
        "model_version_ids": ["model-1"],
        "dataset_version_id": "dataset-version-1",
        "feature_set_version_id": "feature-version-1",
        "risk_profile_id": "risk-1",
        "backtest_run_id": "run-1",
    }


def _model_payload() -> dict[str, object]:
    return {
        "id": "model-1",
        "version_tag": "v1",
        "framework": "sklearn",
        "model_path": "lakehouse/models/model-1.pkl",
        "status": "REGISTERED",
        "feature_hash": "abc",
        "config_json": {"lookback": 20},
    }


def _model_config_payload() -> dict[str, object]:
    return {"model_id": "model-1", "config_json": {"lookback": 20}}


def _model_signature_payload() -> dict[str, object]:
    return {
        "id": "signature-1",
        "model_id": "model-1",
        "input_schema": {"features": ["close"]},
        "output_schema": {"signal": "float"},
        "compatible_adapters": ["ThresholdStrategyAdapter"],
    }


def _feature_comparison_payload() -> dict[str, object]:
    return {
        "compatible": True,
        "model_a_id": "model-1",
        "model_b_id": "model-2",
        "feature_hash_a": "abc",
        "feature_hash_b": "abc",
    }


def _dataset_payload() -> dict[str, object]:
    return {"id": "dataset-1", "name": "bars", "symbol": "EURUSD", "data_type": "ohlcv"}


def _dataset_version_payload() -> dict[str, object]:
    return {
        "id": "dataset-version-1",
        "dataset_id": "dataset-1",
        "version_tag": "v1",
        "status": "FROZEN",
        "source_providers": ["csv"],
    }


def _feature_set_payload() -> dict[str, object]:
    return {
        "id": "feature-1",
        "name": "features",
        "feature_config": {"rules": ["return_1"]},
        "feature_lookback": 20,
    }


def _feature_version_payload() -> dict[str, object]:
    return {
        "id": "feature-version-1",
        "definition_id": "feature-1",
        "dataset_version_id": "dataset-version-1",
        "version_tag": "v1",
        "status": "MATERIALIZED",
    }


def _label_set_payload() -> dict[str, object]:
    return {
        "id": "label-set-1",
        "name": "forward-return",
        "label_config": {"builder": "cadlag_sdk.labels:ForwardValue", "params": {"bars_ahead": 1}},
        "builder_version": "1",
        "label_schema": {"columns": [{"name": "y", "type": "float"}], "horizon": 1, "sampling": "every_bar"},
        "spec_hash": "a" * 64,
    }


def _label_version_payload() -> dict[str, object]:
    return {
        "id": "label-version-1",
        "definition_id": "label-set-1",
        "feature_set_version_id": "feature-version-1",
        "version_tag": "labels-v1",
        "status": "MATERIALIZED",
        "row_count": 100,
        "sample_count": 90,
    }


def _label_source_payload() -> dict[str, object]:
    return {
        "definition_id": "label-set-1",
        "import_path": "my_labels.builders:MyLabel",
        "version": "3",
        "source_sha256": "b" * 64,
        "source_text": "class MyLabel: ...",
    }


def _label_verify_payload() -> dict[str, object]:
    return {"match": True, "columns": {"y": {"differing_rows": 0, "max_abs_diff": 0.0}}}


def _validation_report_payload() -> dict[str, object]:
    return {
        "id": "report-1",
        "report_type": "backtest",
        "pass_fail": "PASS",
        "promotion_eligible": True,
        "label_set_version_id": "label-version-1",
    }


def _validation_payload() -> dict[str, object]:
    return {"eligible": True, "reason": "all gates passed", "missing_gates": []}


def _backtest_payload() -> dict[str, object]:
    return {
        "run_id": "run-1",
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


def _sweep_history_payload() -> dict[str, object]:
    return {
        "parent_run_id": "sweep-1",
        "strategy_version_id": "strategy-1",
        "symbol": "EURUSD",
        "interval": "1h",
        "start_date": "2026-01-01T00:00:00Z",
        "end_date": "2026-01-31T00:00:00Z",
        "total_combinations": 4,
        "created_at": "2026-02-01T00:00:00Z",
    }


def _sweep_summary_payload() -> dict[str, object]:
    return {
        **_sweep_history_payload(),
        "best_run_id": "run-1",
        "best_metrics": {"sharpe_ratio": 1.4},
    }


def _sweep_result_payload() -> dict[str, object]:
    result = _backtest_payload()
    return {
        "mode": "sweep",
        "parent_run_id": "sweep-1",
        "results": [result],
        "best_result": result,
        "total_combinations": 4,
    }


def _backtest_comparison_payload() -> dict[str, object]:
    return {"run_ids": ["run-1", "run-2"], "metrics": {"run-1": {"sharpe_ratio": 1.2}}, "best_run_id": "run-1"}


def _deployment_payload() -> dict[str, object]:
    return {
        "id": "deployment-1",
        "mode": "paper",
        "status": "RUNNING",
        "deployment_type": "single",
        "chain_count": 1,
        "chains": [{"chain_id": "chain-a", "status": "RUNNING"}],
    }


def _live_session_payload() -> dict[str, object]:
    return {
        "id": "session-1",
        "deployment_id": "deployment-1",
        "chain_id": "chain-a",
        "mode": "paper",
        "status": "RUNNING",
        "strategy_version_id": "strategy-1",
        "metadata": {},
    }


def _live_metrics_payload() -> dict[str, object]:
    return {
        "session_id": "session-1",
        "chain_id": "chain-a",
        "timestamp": "2026-01-01T00:00:00Z",
        "equity": 10100.0,
        "cash": 9900.0,
        "position_value": 200.0,
        "realized_pnl": 50.0,
        "unrealized_pnl": 50.0,
        "drawdown": 0.01,
        "open_positions": 1,
    }


def _position_payload() -> dict[str, object]:
    return {
        "symbol": "EURUSD",
        "quantity": 1000.0,
        "avg_price": 1.09,
        "current_price": 1.1,
        "unrealized_pnl": 10.0,
        "side": "long",
    }


def _order_payload() -> dict[str, object]:
    return {
        "order_id": "order-1",
        "timestamp": "2026-01-01T00:00:00Z",
        "symbol": "EURUSD",
        "direction": "BUY",
        "quantity": 1000.0,
        "order_type": "MARKET",
        "status": "FILLED",
        "strategy_version_id": "strategy-1",
        "tag": "chain-a",
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z",
    }


def _fill_payload() -> dict[str, object]:
    return {
        "fill_id": "fill-1",
        "order_id": "order-1",
        "timestamp": "2026-01-01T00:00:00Z",
        "fill_price": 1.1,
        "quantity": 1000.0,
        "commission": 1.0,
        "slippage_bps": 0.5,
    }


def _pipeline_payload() -> dict[str, object]:
    return {
        "id": "22222222-2222-2222-2222-222222222222",
        "pipeline_type": "prediction_materialization",
        "status": "RUNNING",
        "created_by": "sdk-test",
    }


def _ingest_payload() -> dict[str, object]:
    return {
        "rows_ingested": 10,
        "questdb_rows": 10,
        "parquet_rows": 10,
        "symbol": "EURUSD",
        "interval": "1h",
        "source_providers": ["csv"],
        "dataset_id": "dataset-1",
        "dataset_name": "bars",
    }


def _bar_payload() -> dict[str, object]:
    return {
        "symbol": "EURUSD",
        "interval": "1h",
        "timestamp": "2026-01-01T00:00:00Z",
        "open": 1.0,
        "high": 1.2,
        "low": 0.9,
        "close": 1.1,
        "volume": 1000.0,
    }


def _catalog_payload() -> dict[str, object]:
    return {
        "symbols": [
            {
                "symbol": "EURUSD",
                "intervals": ["1h"],
                "date_range": {"min": "2026-01-01", "max": "2026-01-31"},
                "row_count": 10,
            }
        ]
    }


def _prediction_payload() -> dict[str, object]:
    return {
        "timestamp": "2026-01-01T00:00:00Z",
        "output_type": "probability",
        "output": {"long": 0.7},
        "confidence": 0.8,
    }


def _market_status_payload() -> dict[str, object]:
    return {"available": True, "sources": [{"source_id": "mt5", "connected": True, "subscribers": 1}]}


def _audit_payload() -> dict[str, object]:
    return {
        "id": "event-1",
        "entity_type": "strategy",
        "entity_id": "strategy-1",
        "action": "CREATE",
        "actor": "sdk-test",
    }


def _experiment_payload() -> dict[str, object]:
    return {"id": "experiment-1", "name": "exp", "model_version": "model-1", "status": "RUNNING"}


def _experiment_comparison_payload() -> dict[str, object]:
    return {
        "experiment_ids": ["experiment-1"],
        "metrics": {"experiment-1": {"loss": 0.1}},
        "best_per_metric": {"loss": "experiment-1"},
    }


def _risk_payload() -> dict[str, object]:
    return {
        "name": "default",
        "version": 1,
        "max_drawdown": 0.2,
        "max_position_count": 5,
        "max_exposure_symbol": 0.5,
        "sizing_method": "fixed_fractional",
        "risk_per_trade": 0.01,
        "is_active": True,
    }


def _config_payload() -> dict[str, object]:
    return {"config": {"risk": {"default": 0.01}}}


def test_root_clients_expose_cached_module_clients() -> None:
    client = CadlagClient(config=ClientConfig())
    async_client = AsyncCadlagClient(config=ClientConfig())

    assert isinstance(client.strategies, StrategiesClient)
    assert client.strategies is client.strategies
    assert isinstance(client.models, ModelsClient)
    assert isinstance(client.datasets, DatasetsClient)
    assert isinstance(client.feature_sets, FeatureSetsClient)
    assert isinstance(client.label_sets, LabelSetsClient)
    assert client.label_sets is client.label_sets
    assert isinstance(client.validation, ValidationClient)
    assert isinstance(client.backtest, BacktestClient)
    assert isinstance(client.deployments, DeploymentsClient)
    assert isinstance(client.live, LiveClient)
    assert isinstance(client.pipeline, PipelineClient)
    assert isinstance(client.data, DataClient)
    assert isinstance(client.audit, AuditClient)
    assert isinstance(client.experiments, ExperimentsClient)
    assert isinstance(client.risk, RiskClient)
    assert isinstance(client.config, ConfigClient)

    assert isinstance(async_client.strategies, AsyncStrategiesClient)
    assert async_client.strategies is async_client.strategies
    assert isinstance(async_client.models, AsyncModelsClient)
    assert isinstance(async_client.datasets, AsyncDatasetsClient)
    assert isinstance(async_client.feature_sets, AsyncFeatureSetsClient)
    assert isinstance(async_client.label_sets, AsyncLabelSetsClient)
    assert async_client.label_sets is async_client.label_sets
    assert isinstance(async_client.validation, AsyncValidationClient)
    assert isinstance(async_client.backtest, AsyncBacktestClient)
    assert isinstance(async_client.deployments, AsyncDeploymentsClient)
    assert isinstance(async_client.live, AsyncLiveClient)
    assert isinstance(async_client.pipeline, AsyncPipelineClient)
    assert isinstance(async_client.data, AsyncDataClient)
    assert isinstance(async_client.audit, AsyncAuditClient)
    assert isinstance(async_client.experiments, AsyncExperimentsClient)
    assert isinstance(async_client.risk, AsyncRiskClient)
    assert isinstance(async_client.config, AsyncConfigClient)


def test_module_clients_use_documented_paths() -> None:
    cases: list[tuple[type[Any], Any, Callable[[Any], object], CallRecord]] = [
        (
            StrategiesClient,
            _strategy_payload(),
            lambda client: client.get("strategy-1"),
            ("GET", "/api/v1/strategies/strategy-1", {}),
        ),
        (ModelsClient, _model_payload(), lambda client: client.get("model-1"), ("GET", "/api/v1/models/model-1", {})),
        (
            DatasetsClient,
            [_dataset_payload()],
            lambda client: client.list(symbol="EURUSD"),
            ("GET", "/api/v1/datasets/", {"params": {"symbol": "EURUSD", "limit": 50, "offset": 0}}),
        ),
        (
            FeatureSetsClient,
            _feature_version_payload(),
            lambda client: client.create_version("feature-1", dataset_version_id="dataset-version-1"),
            ("POST", "/api/v1/feature-sets/feature-1/versions", {"json": {"dataset_version_id": "dataset-version-1"}}),
        ),
        (
            LabelSetsClient,
            _label_verify_payload(),
            lambda client: client.verify("label-version-1"),
            ("POST", "/api/v1/label-sets/versions/label-version-1/verify", {}),
        ),
        (
            ValidationClient,
            _validation_payload(),
            lambda client: client.get_promotion_eligibility("strategy-1"),
            ("GET", "/api/v1/validation/promotion/strategy-1", {}),
        ),
        (
            BacktestClient,
            _backtest_comparison_payload(),
            lambda client: client.compare(["run-1", "run-2"]),
            ("POST", "/api/v1/backtest/compare", {"json": {"run_ids": ["run-1", "run-2"]}}),
        ),
        (
            DeploymentsClient,
            _deployment_payload(),
            lambda client: client.add_chain("deployment-1", strategy_version_id="strategy-1"),
            ("POST", "/api/v1/deployments/deployment-1/chains", {"json": {"strategy_version_id": "strategy-1"}}),
        ),
        (
            LiveClient,
            [_position_payload()],
            lambda client: client.get_positions("session-1"),
            ("GET", "/api/v1/live/sessions/session-1/positions", {}),
        ),
        (
            PipelineClient,
            _pipeline_payload(),
            lambda client: client.materialize_predictions(model_version_id="model-1"),
            ("POST", "/api/v1/pipeline/predictions/materialize", {"json": {"model_version_id": "model-1"}}),
        ),
        (
            DataClient,
            [_bar_payload()],
            lambda client: client.query_ohlcv("EURUSD", "1h", "2026-01-01", "2026-01-31"),
            (
                "GET",
                "/api/v1/data/ohlcv",
                {
                    "params": {
                        "symbol": "EURUSD",
                        "interval": "1h",
                        "start_date": "2026-01-01",
                        "end_date": "2026-01-31",
                        "source": "auto",
                    }
                },
            ),
        ),
        (
            AuditClient,
            [_audit_payload()],
            lambda client: client.query(entity_type="strategy"),
            ("GET", "/api/v1/audit", {"params": {"entity_type": "strategy", "limit": 100}}),
        ),
        (
            ExperimentsClient,
            _experiment_comparison_payload(),
            lambda client: client.compare(["experiment-1"]),
            ("GET", "/api/v1/experiments/compare", {"params": {"experiment_ids": ["experiment-1"]}}),
        ),
        (
            RiskClient,
            _risk_payload(),
            lambda client: client.get_profile("risk-1"),
            ("GET", "/api/v1/risk/profiles/risk-1", {}),
        ),
        (
            ConfigClient,
            {"key_path": "risk.default", "value": 0.01},
            lambda client: client.get_value("risk.default"),
            ("GET", "/api/v1/config/risk.default", {}),
        ),
    ]

    for client_type, payload, invoke, expected in cases:
        transport = RecordingSyncTransport(payload)
        invoke(client_type(transport))
        assert transport.calls == [expected]


def _module_method_cases() -> list[MethodCase]:
    return [
        (
            "strategies.register",
            StrategiesClient,
            _strategy_payload(),
            lambda client: client.register(strategy_name="momentum", version_tag="v1"),
            ("POST", "/api/v1/strategies/", {"json": {"strategy_name": "momentum", "version_tag": "v1"}}),
            lambda result: result.id,
            "strategy-1",
        ),
        (
            "strategies.get",
            StrategiesClient,
            _strategy_payload(),
            lambda client: client.get("strategy-1"),
            ("GET", "/api/v1/strategies/strategy-1", {}),
            lambda result: result.id,
            "strategy-1",
        ),
        (
            "strategies.list",
            StrategiesClient,
            [_strategy_payload()],
            lambda client: client.list(status="DRAFT", symbol="EURUSD"),
            (
                "GET",
                "/api/v1/strategies/",
                {"params": {"status": "DRAFT", "symbol": "EURUSD", "limit": 50, "offset": 0}},
            ),
            lambda result: result[0].id,
            "strategy-1",
        ),
        (
            "strategies.update_status",
            StrategiesClient,
            _strategy_payload(),
            lambda client: client.update_status("strategy-1", "LIVE", reason="ok", validated_bindings_id="binding-1"),
            (
                "PATCH",
                "/api/v1/strategies/strategy-1/status",
                {"json": {"status": "LIVE", "reason": "ok", "validated_bindings_id": "binding-1"}},
            ),
            lambda result: result.id,
            "strategy-1",
        ),
        (
            "strategies.update_allocation",
            StrategiesClient,
            _strategy_payload(),
            lambda client: client.update_allocation("strategy-1", {"risk": 0.5}),
            ("PUT", "/api/v1/strategies/strategy-1/allocation", {"json": {"allocation": {"risk": 0.5}}}),
            lambda result: result.id,
            "strategy-1",
        ),
        (
            "strategies.update_params",
            StrategiesClient,
            _strategy_payload(),
            lambda client: client.update_params("strategy-1", {"lookback": 20}),
            ("PUT", "/api/v1/strategies/strategy-1/params", {"json": {"selected_params": {"lookback": 20}}}),
            lambda result: result.id,
            "strategy-1",
        ),
        (
            "strategies.get_bindings",
            StrategiesClient,
            _strategy_bindings_payload(),
            lambda client: client.get_bindings("strategy-1"),
            ("GET", "/api/v1/strategies/strategy-1/bindings", {}),
            lambda result: result.backtest_run_id,
            "run-1",
        ),
        (
            "models.register",
            ModelsClient,
            _model_payload(),
            lambda client: client.register(version_tag="v1"),
            ("POST", "/api/v1/models/", {"json": {"version_tag": "v1"}}),
            lambda result: result.id,
            "model-1",
        ),
        (
            "models.get",
            ModelsClient,
            _model_payload(),
            lambda client: client.get("model-1"),
            ("GET", "/api/v1/models/model-1", {}),
            lambda result: result.id,
            "model-1",
        ),
        (
            "models.list",
            ModelsClient,
            [_model_payload()],
            lambda client: client.list(status="REGISTERED", framework="sklearn"),
            (
                "GET",
                "/api/v1/models/",
                {"params": {"status": "REGISTERED", "framework": "sklearn", "limit": 50, "offset": 0}},
            ),
            lambda result: result[0].id,
            "model-1",
        ),
        (
            "models.update_status",
            ModelsClient,
            _model_payload(),
            lambda client: client.update_status("model-1", "VALIDATED", reason="ok"),
            ("PATCH", "/api/v1/models/model-1/status", {"json": {"status": "VALIDATED", "reason": "ok"}}),
            lambda result: result.id,
            "model-1",
        ),
        (
            "models.get_config",
            ModelsClient,
            _model_config_payload(),
            lambda client: client.get_config("model-1"),
            ("GET", "/api/v1/models/model-1/config", {}),
            lambda result: result.config_json["lookback"],
            20,
        ),
        (
            "models.get_signature",
            ModelsClient,
            _model_signature_payload(),
            lambda client: client.get_signature("model-1"),
            ("GET", "/api/v1/models/model-1/signature", {}),
            lambda result: result.id,
            "signature-1",
        ),
        (
            "models.compare_features",
            ModelsClient,
            _feature_comparison_payload(),
            lambda client: client.compare_features("model-1", "model-2"),
            (
                "POST",
                "/api/v1/models/compare-features",
                {"json": {"model_id_a": "model-1", "model_id_b": "model-2"}},
            ),
            lambda result: result.compatible,
            True,
        ),
        (
            "models.list_orphaned",
            ModelsClient,
            [_model_payload()],
            lambda client: client.list_orphaned(),
            ("GET", "/api/v1/models/orphaned", {}),
            lambda result: result[0].id,
            "model-1",
        ),
        (
            "datasets.register",
            DatasetsClient,
            _dataset_payload(),
            lambda client: client.register(name="bars"),
            ("POST", "/api/v1/datasets/", {"json": {"name": "bars"}}),
            lambda result: result.id,
            "dataset-1",
        ),
        (
            "datasets.list",
            DatasetsClient,
            [_dataset_payload()],
            lambda client: client.list(symbol="EURUSD", data_type="ohlcv"),
            (
                "GET",
                "/api/v1/datasets/",
                {"params": {"symbol": "EURUSD", "data_type": "ohlcv", "limit": 50, "offset": 0}},
            ),
            lambda result: result[0].id,
            "dataset-1",
        ),
        (
            "datasets.get",
            DatasetsClient,
            _dataset_payload(),
            lambda client: client.get("dataset-1"),
            ("GET", "/api/v1/datasets/dataset-1", {}),
            lambda result: result.id,
            "dataset-1",
        ),
        (
            "datasets.freeze",
            DatasetsClient,
            _dataset_version_payload(),
            lambda client: client.freeze("dataset-1", version_tag="v1"),
            ("POST", "/api/v1/datasets/dataset-1/freeze", {"json": {"version_tag": "v1"}}),
            lambda result: result.id,
            "dataset-version-1",
        ),
        (
            "datasets.list_versions",
            DatasetsClient,
            [_dataset_version_payload()],
            lambda client: client.list_versions("dataset-1", status="FROZEN"),
            ("GET", "/api/v1/datasets/dataset-1/versions", {"params": {"status": "FROZEN"}}),
            lambda result: result[0].id,
            "dataset-version-1",
        ),
        (
            "datasets.resolve_version",
            DatasetsClient,
            _dataset_version_payload(),
            lambda client: client.resolve_version("dataset-version-1"),
            ("GET", "/api/v1/datasets/versions/dataset-version-1", {}),
            lambda result: result.id,
            "dataset-version-1",
        ),
        (
            "datasets.update_version_status",
            DatasetsClient,
            _dataset_version_payload(),
            lambda client: client.update_version_status("dataset-version-1", "ARCHIVED", reason="old"),
            (
                "PATCH",
                "/api/v1/datasets/versions/dataset-version-1/status",
                {"json": {"status": "ARCHIVED", "reason": "old"}},
            ),
            lambda result: result.status,
            "FROZEN",
        ),
        (
            "feature_sets.register",
            FeatureSetsClient,
            _feature_set_payload(),
            lambda client: client.register(name="features"),
            ("POST", "/api/v1/feature-sets/", {"json": {"name": "features"}}),
            lambda result: result.id,
            "feature-1",
        ),
        (
            "feature_sets.list",
            FeatureSetsClient,
            [_feature_set_payload()],
            lambda client: client.list(),
            ("GET", "/api/v1/feature-sets/", {"params": {"limit": 50, "offset": 0}}),
            lambda result: result[0].id,
            "feature-1",
        ),
        (
            "feature_sets.get",
            FeatureSetsClient,
            _feature_set_payload(),
            lambda client: client.get("feature-1"),
            ("GET", "/api/v1/feature-sets/feature-1", {}),
            lambda result: result.id,
            "feature-1",
        ),
        (
            "feature_sets.create_version",
            FeatureSetsClient,
            _feature_version_payload(),
            lambda client: client.create_version("feature-1", dataset_version_id="dataset-version-1"),
            ("POST", "/api/v1/feature-sets/feature-1/versions", {"json": {"dataset_version_id": "dataset-version-1"}}),
            lambda result: result.id,
            "feature-version-1",
        ),
        (
            "feature_sets.list_versions",
            FeatureSetsClient,
            [_feature_version_payload()],
            lambda client: client.list_versions("feature-1", status="MATERIALIZED"),
            (
                "GET",
                "/api/v1/feature-sets/versions/",
                {"params": {"definition_id": "feature-1", "status": "MATERIALIZED"}},
            ),
            lambda result: result[0].id,
            "feature-version-1",
        ),
        (
            "feature_sets.resolve_version",
            FeatureSetsClient,
            _feature_version_payload(),
            lambda client: client.resolve_version("feature-version-1"),
            ("GET", "/api/v1/feature-sets/versions/feature-version-1", {}),
            lambda result: result.id,
            "feature-version-1",
        ),
        (
            "feature_sets.update_version_status",
            FeatureSetsClient,
            _feature_version_payload(),
            lambda client: client.update_version_status("feature-version-1", "ARCHIVED", reason="old"),
            (
                "PATCH",
                "/api/v1/feature-sets/versions/feature-version-1/status",
                {"json": {"status": "ARCHIVED", "reason": "old"}},
            ),
            lambda result: result.id,
            "feature-version-1",
        ),
        (
            "label_sets.list",
            LabelSetsClient,
            [_label_set_payload()],
            lambda client: client.list(),
            ("GET", "/api/v1/label-sets/", {"params": {"limit": 50, "offset": 0}}),
            lambda result: result[0].id,
            "label-set-1",
        ),
        (
            "label_sets.get",
            LabelSetsClient,
            _label_set_payload(),
            lambda client: client.get("label-set-1"),
            ("GET", "/api/v1/label-sets/label-set-1", {}),
            lambda result: result.name,
            "forward-return",
        ),
        (
            "label_sets.get_source",
            LabelSetsClient,
            _label_source_payload(),
            lambda client: client.get_source("label-set-1"),
            ("GET", "/api/v1/label-sets/label-set-1/source", {}),
            lambda result: result.import_path,
            "my_labels.builders:MyLabel",
        ),
        (
            "label_sets.list_versions",
            LabelSetsClient,
            [_label_version_payload()],
            lambda client: client.list_versions("label-set-1", status="MATERIALIZED"),
            (
                "GET",
                "/api/v1/label-sets/versions/",
                {"params": {"definition_id": "label-set-1", "status": "MATERIALIZED", "limit": 50, "offset": 0}},
            ),
            lambda result: result[0].id,
            "label-version-1",
        ),
        (
            "label_sets.list_versions_by_feature_set_version",
            LabelSetsClient,
            [_label_version_payload()],
            lambda client: client.list_versions(feature_set_version_id="feature-version-1", limit=5, offset=10),
            (
                "GET",
                "/api/v1/label-sets/versions/",
                {"params": {"feature_set_version_id": "feature-version-1", "limit": 5, "offset": 10}},
            ),
            lambda result: result[0].feature_set_version_id,
            "feature-version-1",
        ),
        (
            "label_sets.get_version",
            LabelSetsClient,
            _label_version_payload(),
            lambda client: client.get_version("label-version-1"),
            ("GET", "/api/v1/label-sets/versions/label-version-1", {}),
            lambda result: result.sample_count,
            90,
        ),
        (
            "label_sets.update_status",
            LabelSetsClient,
            _label_version_payload(),
            lambda client: client.update_status("label-version-1", "STALE", reason="inputs changed"),
            (
                "PATCH",
                "/api/v1/label-sets/versions/label-version-1/status",
                {"json": {"status": "STALE", "reason": "inputs changed"}},
            ),
            lambda result: result.id,
            "label-version-1",
        ),
        (
            "label_sets.verify",
            LabelSetsClient,
            _label_verify_payload(),
            lambda client: client.verify("label-version-1"),
            ("POST", "/api/v1/label-sets/versions/label-version-1/verify", {}),
            lambda result: result.match,
            True,
        ),
        (
            "label_sets.verify_with_read_timeout",
            LabelSetsClient,
            _label_verify_payload(),
            lambda client: client.verify("label-version-1", read_timeout=600.0),
            ("POST", "/api/v1/label-sets/versions/label-version-1/verify", {"read_timeout": 600.0}),
            lambda result: result.columns["y"].differing_rows,
            0,
        ),
        (
            "validation.list_reports",
            ValidationClient,
            [_validation_report_payload()],
            lambda client: client.list_reports(report_type="backtest", strategy_version_id="strategy-1"),
            (
                "GET",
                "/api/v1/validation/reports",
                {"params": {"report_type": "backtest", "strategy_version_id": "strategy-1", "limit": 50}},
            ),
            lambda result: result[0].id,
            "report-1",
        ),
        (
            "validation.get_report",
            ValidationClient,
            _validation_report_payload(),
            lambda client: client.get_report("report-1"),
            ("GET", "/api/v1/validation/reports/report-1", {}),
            lambda result: (
                result.id,
                result.label_set_version_id,
                "label_set_version_id" in type(result).model_fields,
            ),
            ("report-1", "label-version-1", True),
        ),
        (
            "validation.get_promotion_eligibility",
            ValidationClient,
            _validation_payload(),
            lambda client: client.get_promotion_eligibility("strategy-1"),
            ("GET", "/api/v1/validation/promotion/strategy-1", {}),
            lambda result: result.eligible,
            True,
        ),
        (
            "validation.register_report",
            ValidationClient,
            _validation_report_payload(),
            lambda client: client.register_report(report_type="backtest"),
            ("POST", "/api/v1/validation/reports", {"json": {"report_type": "backtest"}}),
            lambda result: result.id,
            "report-1",
        ),
        (
            "backtest.run",
            BacktestClient,
            _backtest_payload(),
            lambda client: client.run(strategy_version_id="strategy-1"),
            ("POST", "/api/v1/backtest/run", {"json": {"strategy_version_id": "strategy-1"}}),
            lambda result: result.total_pnl,
            250.0,
        ),
        (
            "backtest.list_results",
            BacktestClient,
            [_backtest_payload()],
            lambda client: client.list_results(strategy_version_id="strategy-1"),
            (
                "GET",
                "/api/v1/backtest/results",
                {"params": {"strategy_version_id": "strategy-1", "limit": 100, "offset": 0}},
            ),
            lambda result: result[0].run_id,
            "run-1",
        ),
        (
            "backtest.get_result",
            BacktestClient,
            _backtest_payload(),
            lambda client: client.get_result("run-1"),
            ("GET", "/api/v1/backtest/results/run-1", {}),
            lambda result: result.run_id,
            "run-1",
        ),
        (
            "backtest.delete_result",
            BacktestClient,
            {},
            lambda client: client.delete_result("run-1"),
            ("DELETE", "/api/v1/backtest/results/run-1", {}),
            lambda result: result,
            None,
        ),
        (
            "backtest.list_sweeps",
            BacktestClient,
            [_sweep_history_payload()],
            lambda client: client.list_sweeps(strategy_version_id="strategy-1"),
            (
                "GET",
                "/api/v1/backtest/sweeps",
                {"params": {"strategy_version_id": "strategy-1", "limit": 100, "offset": 0}},
            ),
            lambda result: result[0].parent_run_id,
            "sweep-1",
        ),
        (
            "backtest.get_sweep_summary",
            BacktestClient,
            _sweep_summary_payload(),
            lambda client: client.get_sweep_summary("sweep-1"),
            ("GET", "/api/v1/backtest/sweeps/sweep-1", {}),
            lambda result: result.best_run_id,
            "run-1",
        ),
        (
            "backtest.get_sweep_results",
            BacktestClient,
            _sweep_result_payload(),
            lambda client: client.get_sweep_results("sweep-1", include_artifacts=True),
            ("GET", "/api/v1/backtest/sweeps/sweep-1/results", {"params": {"include_artifacts": True}}),
            lambda result: result.parent_run_id,
            "sweep-1",
        ),
        (
            "backtest.delete_sweep",
            BacktestClient,
            {},
            lambda client: client.delete_sweep("sweep-1"),
            ("DELETE", "/api/v1/backtest/sweeps/sweep-1", {}),
            lambda result: result,
            None,
        ),
        (
            "backtest.compare",
            BacktestClient,
            _backtest_comparison_payload(),
            lambda client: client.compare(["run-1", "run-2"]),
            ("POST", "/api/v1/backtest/compare", {"json": {"run_ids": ["run-1", "run-2"]}}),
            lambda result: result.best_run_id,
            "run-1",
        ),
        (
            "deployments.create",
            DeploymentsClient,
            _deployment_payload(),
            lambda client: client.create(mode="paper"),
            ("POST", "/api/v1/deployments/", {"json": {"mode": "paper"}}),
            lambda result: result.id,
            "deployment-1",
        ),
        (
            "deployments.list",
            DeploymentsClient,
            [_deployment_payload()],
            lambda client: client.list(status="RUNNING", mode="paper"),
            (
                "GET",
                "/api/v1/deployments/",
                {"params": {"status": "RUNNING", "mode": "paper", "limit": 100, "offset": 0}},
            ),
            lambda result: result[0].id,
            "deployment-1",
        ),
        (
            "deployments.get",
            DeploymentsClient,
            _deployment_payload(),
            lambda client: client.get("deployment-1"),
            ("GET", "/api/v1/deployments/deployment-1", {}),
            lambda result: result.id,
            "deployment-1",
        ),
        (
            "deployments.add_chain",
            DeploymentsClient,
            _deployment_payload(),
            lambda client: client.add_chain("deployment-1", strategy_version_id="strategy-1"),
            ("POST", "/api/v1/deployments/deployment-1/chains", {"json": {"strategy_version_id": "strategy-1"}}),
            lambda result: result.id,
            "deployment-1",
        ),
        (
            "deployments.remove_chain",
            DeploymentsClient,
            _deployment_payload(),
            lambda client: client.remove_chain("deployment-1", "chain-a"),
            ("DELETE", "/api/v1/deployments/deployment-1/chains/chain-a", {}),
            lambda result: result.id,
            "deployment-1",
        ),
        (
            "deployments.stop",
            DeploymentsClient,
            _deployment_payload(),
            lambda client: client.stop("deployment-1"),
            ("POST", "/api/v1/deployments/deployment-1/stop", {}),
            lambda result: result.id,
            "deployment-1",
        ),
        (
            "live.list_sessions",
            LiveClient,
            [_live_session_payload()],
            lambda client: client.list_sessions(deployment_id="deployment-1", status="RUNNING", mode="paper"),
            (
                "GET",
                "/api/v1/live/sessions",
                {
                    "params": {
                        "deployment_id": "deployment-1",
                        "status": "RUNNING",
                        "mode": "paper",
                        "limit": 100,
                        "offset": 0,
                    }
                },
            ),
            lambda result: result[0].id,
            "session-1",
        ),
        (
            "live.get_session",
            LiveClient,
            _live_session_payload(),
            lambda client: client.get_session("session-1"),
            ("GET", "/api/v1/live/sessions/session-1", {}),
            lambda result: result.id,
            "session-1",
        ),
        (
            "live.get_positions",
            LiveClient,
            [_position_payload()],
            lambda client: client.get_positions("session-1"),
            ("GET", "/api/v1/live/sessions/session-1/positions", {}),
            lambda result: result[0].symbol,
            "EURUSD",
        ),
        (
            "live.get_metrics",
            LiveClient,
            _live_metrics_payload(),
            lambda client: client.get_metrics("session-1"),
            ("GET", "/api/v1/live/sessions/session-1/metrics", {}),
            lambda result: result.equity,
            10100.0,
        ),
        (
            "live.get_orders",
            LiveClient,
            [_order_payload()],
            lambda client: client.get_orders("session-1"),
            ("GET", "/api/v1/live/sessions/session-1/orders", {}),
            lambda result: result[0].order_id,
            "order-1",
        ),
        (
            "live.get_fills",
            LiveClient,
            [_fill_payload()],
            lambda client: client.get_fills("session-1"),
            ("GET", "/api/v1/live/sessions/session-1/fills", {}),
            lambda result: result[0].fill_id,
            "fill-1",
        ),
        (
            "live.pause",
            LiveClient,
            _live_session_payload(),
            lambda client: client.pause("session-1"),
            ("POST", "/api/v1/live/sessions/session-1/pause", {}),
            lambda result: result.id,
            "session-1",
        ),
        (
            "live.close_positions",
            LiveClient,
            _live_session_payload(),
            lambda client: client.close_positions("session-1"),
            ("POST", "/api/v1/live/sessions/session-1/close-positions", {}),
            lambda result: result.id,
            "session-1",
        ),
        (
            "live.close_positions_with_read_timeout",
            LiveClient,
            _live_session_payload(),
            lambda client: client.close_positions("session-1", read_timeout=120.0),
            ("POST", "/api/v1/live/sessions/session-1/close-positions", {"read_timeout": 120.0}),
            lambda result: result.id,
            "session-1",
        ),
        (
            "deployments.stop_with_read_timeout",
            DeploymentsClient,
            _deployment_payload(),
            lambda client: client.stop("deployment-1", read_timeout=120.0),
            ("POST", "/api/v1/deployments/deployment-1/stop", {"read_timeout": 120.0}),
            lambda result: result.id,
            "deployment-1",
        ),
        (
            "deployments.remove_chain_with_read_timeout",
            DeploymentsClient,
            _deployment_payload(),
            lambda client: client.remove_chain("deployment-1", "chain-a", read_timeout=120.0),
            ("DELETE", "/api/v1/deployments/deployment-1/chains/chain-a", {"read_timeout": 120.0}),
            lambda result: result.id,
            "deployment-1",
        ),
        (
            "live.resume",
            LiveClient,
            _live_session_payload(),
            lambda client: client.resume("session-1"),
            ("POST", "/api/v1/live/sessions/session-1/resume", {}),
            lambda result: result.id,
            "session-1",
        ),
        (
            "pipeline.start_training",
            PipelineClient,
            _pipeline_payload(),
            lambda client: client.start_training(strategy_version_id="strategy-1"),
            ("POST", "/api/v1/pipeline/training", {"json": {"strategy_version_id": "strategy-1"}}),
            lambda result: result.id,
            "22222222-2222-2222-2222-222222222222",
        ),
        (
            "pipeline.start_validation",
            PipelineClient,
            _pipeline_payload(),
            lambda client: client.start_validation(strategy_version_id="strategy-1"),
            ("POST", "/api/v1/pipeline/validation", {"json": {"strategy_version_id": "strategy-1"}}),
            lambda result: result.id,
            "22222222-2222-2222-2222-222222222222",
        ),
        (
            "pipeline.list_runs",
            PipelineClient,
            [_pipeline_payload()],
            lambda client: client.list_runs(status="RUNNING", pipeline_type="training"),
            (
                "GET",
                "/api/v1/pipeline/runs",
                {"params": {"status": "RUNNING", "pipeline_type": "training", "limit": 100, "offset": 0}},
            ),
            lambda result: result[0].id,
            "22222222-2222-2222-2222-222222222222",
        ),
        (
            "pipeline.get_run",
            PipelineClient,
            _pipeline_payload(),
            lambda client: client.get_run("run-1"),
            ("GET", "/api/v1/pipeline/runs/run-1", {}),
            lambda result: result.id,
            "22222222-2222-2222-2222-222222222222",
        ),
        (
            "pipeline.cancel_run",
            PipelineClient,
            _pipeline_payload(),
            lambda client: client.cancel_run("run-1"),
            ("POST", "/api/v1/pipeline/runs/run-1/cancel", {}),
            lambda result: result.id,
            "22222222-2222-2222-2222-222222222222",
        ),
        (
            "pipeline.materialize_predictions",
            PipelineClient,
            _pipeline_payload(),
            lambda client: client.materialize_predictions(model_version_id="model-1"),
            ("POST", "/api/v1/pipeline/predictions/materialize", {"json": {"model_version_id": "model-1"}}),
            lambda result: result.id,
            "22222222-2222-2222-2222-222222222222",
        ),
        (
            "data.ingest",
            DataClient,
            _ingest_payload(),
            lambda client: client.ingest(source="csv", source_id="local", symbol="EURUSD", interval="1h"),
            (
                "POST",
                "/api/v1/data/ingest",
                {
                    "json": {
                        "source": "csv",
                        "source_id": "local",
                        "symbol": "EURUSD",
                        "interval": "1h",
                        "on_existing": "keep",
                    }
                },
            ),
            lambda result: result.rows_ingested,
            10,
        ),
        (
            "data.query_ohlcv",
            DataClient,
            [_bar_payload()],
            lambda client: client.query_ohlcv("EURUSD", "1h", "2026-01-01", "2026-01-31"),
            (
                "GET",
                "/api/v1/data/ohlcv",
                {
                    "params": {
                        "symbol": "EURUSD",
                        "interval": "1h",
                        "start_date": "2026-01-01",
                        "end_date": "2026-01-31",
                        "source": "auto",
                    }
                },
            ),
            lambda result: result[0].symbol,
            "EURUSD",
        ),
        (
            "data.get_catalog",
            DataClient,
            _catalog_payload(),
            lambda client: client.get_catalog(),
            ("GET", "/api/v1/data/catalog", {}),
            lambda result: result.symbols[0].symbol,
            "EURUSD",
        ),
        (
            "data.query_predictions",
            DataClient,
            [_prediction_payload()],
            lambda client: client.query_predictions("model-1", "2026-01-01", "2026-01-31"),
            (
                "GET",
                "/api/v1/data/predictions",
                {
                    "params": {
                        "model_version_id": "model-1",
                        "start_date": "2026-01-01",
                        "end_date": "2026-01-31",
                    }
                },
            ),
            lambda result: result[0].confidence,
            0.8,
        ),
        (
            "data.get_market_data_status",
            DataClient,
            _market_status_payload(),
            lambda client: client.get_market_data_status(),
            ("GET", "/api/v1/data/market-data/status", {}),
            lambda result: result.sources[0].source_id,
            "mt5",
        ),
        (
            "audit.query",
            AuditClient,
            [_audit_payload()],
            lambda client: client.query(entity_type="strategy", entity_id="strategy-1", action="CREATE"),
            (
                "GET",
                "/api/v1/audit",
                {"params": {"entity_type": "strategy", "entity_id": "strategy-1", "action": "CREATE", "limit": 100}},
            ),
            lambda result: result[0].id,
            "event-1",
        ),
        (
            "audit.get",
            AuditClient,
            _audit_payload(),
            lambda client: client.get("event-1"),
            ("GET", "/api/v1/audit/event-1", {}),
            lambda result: result.id,
            "event-1",
        ),
        (
            "experiments.create",
            ExperimentsClient,
            _experiment_payload(),
            lambda client: client.create(name="exp"),
            ("POST", "/api/v1/experiments", {"json": {"name": "exp"}}),
            lambda result: result.id,
            "experiment-1",
        ),
        (
            "experiments.list",
            ExperimentsClient,
            [_experiment_payload()],
            lambda client: client.list(status="RUNNING", model_version="model-1"),
            (
                "GET",
                "/api/v1/experiments",
                {"params": {"status": "RUNNING", "model_version": "model-1", "limit": 50, "offset": 0}},
            ),
            lambda result: result[0].id,
            "experiment-1",
        ),
        (
            "experiments.get",
            ExperimentsClient,
            _experiment_payload(),
            lambda client: client.get("experiment-1"),
            ("GET", "/api/v1/experiments/experiment-1", {}),
            lambda result: result.id,
            "experiment-1",
        ),
        (
            "experiments.log_metric",
            ExperimentsClient,
            {},
            lambda client: client.log_metric("experiment-1", 1, "loss", 0.1),
            (
                "POST",
                "/api/v1/experiments/experiment-1/metrics",
                {"json": {"epoch": 1, "metric_name": "loss", "metric_value": 0.1}},
            ),
            lambda result: result,
            None,
        ),
        (
            "experiments.compare",
            ExperimentsClient,
            _experiment_comparison_payload(),
            lambda client: client.compare(["experiment-1"]),
            ("GET", "/api/v1/experiments/compare", {"params": {"experiment_ids": ["experiment-1"]}}),
            lambda result: result.best_per_metric["loss"],
            "experiment-1",
        ),
        (
            "risk.create_profile",
            RiskClient,
            _risk_payload(),
            lambda client: client.create_profile(name="default"),
            ("POST", "/api/v1/risk/profiles", {"json": {"name": "default"}}),
            lambda result: result.name,
            "default",
        ),
        (
            "risk.list_profiles",
            RiskClient,
            [_risk_payload()],
            lambda client: client.list_profiles(),
            ("GET", "/api/v1/risk/profiles", {"params": {"active_only": True}}),
            lambda result: result[0].name,
            "default",
        ),
        (
            "risk.get_profile",
            RiskClient,
            _risk_payload(),
            lambda client: client.get_profile("risk-1"),
            ("GET", "/api/v1/risk/profiles/risk-1", {}),
            lambda result: result.name,
            "default",
        ),
        (
            "risk.update_profile",
            RiskClient,
            _risk_payload(),
            lambda client: client.update_profile("risk-1", max_drawdown=0.2),
            ("PUT", "/api/v1/risk/profiles/risk-1", {"json": {"max_drawdown": 0.2}}),
            lambda result: result.max_drawdown,
            0.2,
        ),
        (
            "config.get_config",
            ConfigClient,
            _config_payload(),
            lambda client: client.get_config(),
            ("GET", "/api/v1/config", {}),
            lambda result: result.config["risk"]["default"],
            0.01,
        ),
        (
            "config.get_value",
            ConfigClient,
            {"key_path": "risk.default", "value": 0.01},
            lambda client: client.get_value("risk.default"),
            ("GET", "/api/v1/config/risk.default", {}),
            lambda result: result.value,
            0.01,
        ),
    ]


def test_each_sync_module_method_has_direct_happy_path_coverage() -> None:
    for name, client_type, payload, invoke, expected, read_result, expected_value in _module_method_cases():
        transport = RecordingSyncTransport(payload)
        result = invoke(client_type(transport))

        assert transport.calls == [expected], name
        assert read_result(result) == expected_value, name


async def test_each_async_module_method_has_direct_happy_path_coverage() -> None:
    for name, sync_client_type, payload, invoke, expected, read_result, expected_value in _module_method_cases():
        transport = RecordingAsyncTransport(payload)
        result = await invoke(ASYNC_CLIENT_TYPES_BY_SYNC[sync_client_type](transport))

        assert transport.calls == [expected], name
        assert read_result(result) == expected_value, name


async def test_async_module_client_uses_async_transport() -> None:
    transport = RecordingAsyncTransport(_strategy_payload())
    strategy = await AsyncStrategiesClient(transport).get("strategy-1")

    assert strategy.id == "strategy-1"
    assert transport.calls == [("GET", "/api/v1/strategies/strategy-1", {})]


def _warned_strategy_payload() -> dict[str, object]:
    return {**_strategy_payload(), "status": "VALIDATED", "warnings": ["selected_params differ from validated run"]}


_CHAIN_WARNINGS = ["parameters differ from validated run", "send revision 3 to start on them"]


def _warned_deployment_payload() -> dict[str, object]:
    return {
        **_deployment_payload(),
        "chains": [
            {"chain_id": "chain-a", "status": "RUNNING", "warnings": list(_CHAIN_WARNINGS)},
            {"chain_id": "chain-b", "status": "RUNNING", "warnings": []},
        ],
    }


_SESSION_WARNINGS = [
    "session values differ from the validated run: lookback",
    "a later revision 4 is waiting",
    "moved to validated run run-2 at resume",
]


def _warned_session_payload() -> dict[str, object]:
    return {
        **_live_session_payload(),
        "params_revision": 3,
        "params_update_pending": True,
        "warnings": list(_SESSION_WARNINGS),
    }


def test_update_params_raises_python_warning_sync() -> None:
    client = StrategiesClient(RecordingSyncTransport(_warned_strategy_payload()))

    with pytest.warns(UserWarning, match="differ from validated run"):
        response = client.update_params("strategy-1", {"lookback": 20})

    assert response.warnings == ["selected_params differ from validated run"]


async def test_update_params_raises_python_warning_async() -> None:
    client = AsyncStrategiesClient(RecordingAsyncTransport(_warned_strategy_payload()))

    with pytest.warns(UserWarning, match="differ from validated run"):
        await client.update_params("strategy-1", {"lookback": 20})


def test_update_params_without_warning_is_silent() -> None:
    client = StrategiesClient(RecordingSyncTransport(_strategy_payload()))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        client.update_params("strategy-1", {"lookback": 20})


_PREFIXED_CHAIN_WARNINGS = [f"chain chain-a: {message}" for message in _CHAIN_WARNINGS]


def test_create_raises_one_warning_per_chain_warning_sync() -> None:
    client = DeploymentsClient(RecordingSyncTransport(_warned_deployment_payload()))

    with pytest.warns(UserWarning) as record:
        response = client.create(mode="paper")

    assert [str(item.message) for item in record] == _PREFIXED_CHAIN_WARNINGS
    assert all(item.filename == __file__ for item in record)
    assert response.chains[0].warnings == _CHAIN_WARNINGS


async def test_create_raises_one_warning_per_chain_warning_async() -> None:
    client = AsyncDeploymentsClient(RecordingAsyncTransport(_warned_deployment_payload()))

    with pytest.warns(UserWarning) as record:
        response = await client.create(mode="paper")

    assert [str(item.message) for item in record] == _PREFIXED_CHAIN_WARNINGS
    assert all(item.filename == __file__ for item in record)
    assert response.chains[0].warnings == _CHAIN_WARNINGS


def test_add_chain_raises_one_warning_per_chain_warning_sync() -> None:
    client = DeploymentsClient(RecordingSyncTransport(_warned_deployment_payload()))

    with pytest.warns(UserWarning) as record:
        client.add_chain("deployment-1", strategy_version_id="strategy-1")

    assert [str(item.message) for item in record] == _PREFIXED_CHAIN_WARNINGS
    assert all(item.filename == __file__ for item in record)


async def test_add_chain_raises_one_warning_per_chain_warning_async() -> None:
    client = AsyncDeploymentsClient(RecordingAsyncTransport(_warned_deployment_payload()))

    with pytest.warns(UserWarning) as record:
        await client.add_chain("deployment-1", strategy_version_id="strategy-1")

    assert [str(item.message) for item in record] == _PREFIXED_CHAIN_WARNINGS
    assert all(item.filename == __file__ for item in record)


async def test_a_chain_without_warnings_is_silent() -> None:
    sync_client = DeploymentsClient(RecordingSyncTransport(_deployment_payload()))
    async_client = AsyncDeploymentsClient(RecordingAsyncTransport(_deployment_payload()))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sync_client.create(mode="paper")
        sync_client.add_chain("deployment-1", strategy_version_id="strategy-1")
        await async_client.create(mode="paper")
        await async_client.add_chain("deployment-1", strategy_version_id="strategy-1")


async def test_create_passes_params_revision_on_the_shorthand_and_on_each_chain() -> None:
    shorthand = {"strategy_version_id": "strategy-1", "mode": "paper", "params_revision": 3}
    chains = {
        "mode": "paper",
        "chains": [
            {"strategy_version_id": "strategy-1", "params_revision": 3},
            {"strategy_version_id": "strategy-2", "params_revision": 0},
        ],
    }
    for body in (shorthand, chains):
        sync_transport = RecordingSyncTransport(_deployment_payload())
        DeploymentsClient(sync_transport).create(**body)
        async_transport = RecordingAsyncTransport(_deployment_payload())
        await AsyncDeploymentsClient(async_transport).create(**body)

        assert sync_transport.calls == [("POST", "/api/v1/deployments/", {"json": body})]
        assert async_transport.calls == sync_transport.calls


async def test_add_chain_passes_params_revision() -> None:
    for revision in (3, 0):
        expected = [
            (
                "POST",
                "/api/v1/deployments/deployment-1/chains",
                {"json": {"strategy_version_id": "strategy-1", "params_revision": revision}},
            )
        ]
        sync_transport = RecordingSyncTransport(_deployment_payload())
        DeploymentsClient(sync_transport).add_chain(
            "deployment-1", strategy_version_id="strategy-1", params_revision=revision
        )
        async_transport = RecordingAsyncTransport(_deployment_payload())
        await AsyncDeploymentsClient(async_transport).add_chain(
            "deployment-1", strategy_version_id="strategy-1", params_revision=revision
        )

        assert sync_transport.calls == expected
        assert async_transport.calls == expected


async def test_deployment_reads_raise_no_warning() -> None:
    warned = _warned_deployment_payload()
    sync_calls: list[Callable[[DeploymentsClient], Any]] = [
        lambda client: client.get("deployment-1"),
        lambda client: client.list(),
        lambda client: client.remove_chain("deployment-1", "chain-a"),
        lambda client: client.stop("deployment-1"),
    ]
    async_calls: list[Callable[[AsyncDeploymentsClient], Any]] = [
        lambda client: client.get("deployment-1"),
        lambda client: client.list(),
        lambda client: client.remove_chain("deployment-1", "chain-a"),
        lambda client: client.stop("deployment-1"),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for index, sync_call in enumerate(sync_calls):
            payload: object = [warned] if index == 1 else warned
            sync_call(DeploymentsClient(RecordingSyncTransport(payload)))
        for index, async_call in enumerate(async_calls):
            payload = [warned] if index == 1 else warned
            await async_call(AsyncDeploymentsClient(RecordingAsyncTransport(payload)))


_RESUME_PATH = "/api/v1/live/sessions/session-1/resume"


@pytest.mark.parametrize("revision", [3, 0, None])
async def test_resume_sends_the_named_revision_and_no_body_without_one(revision: int | None) -> None:
    expected_kwargs: dict[str, Any] = {} if revision is None else {"json": {"params_revision": revision}}
    sync_transport = RecordingSyncTransport(_live_session_payload())
    async_transport = RecordingAsyncTransport(_live_session_payload())

    if revision is None:
        LiveClient(sync_transport).resume("session-1")
        await AsyncLiveClient(async_transport).resume("session-1")
    else:
        LiveClient(sync_transport).resume("session-1", params_revision=revision)
        await AsyncLiveClient(async_transport).resume("session-1", revision)

    assert sync_transport.calls == [("POST", _RESUME_PATH, expected_kwargs)]
    assert async_transport.calls == sync_transport.calls


def test_resume_raises_one_warning_per_session_warning_sync() -> None:
    client = LiveClient(RecordingSyncTransport(_warned_session_payload()))

    with pytest.warns(UserWarning) as record:
        session = client.resume("session-1")

    assert [str(item.message) for item in record] == _SESSION_WARNINGS
    assert all(item.filename == __file__ for item in record)
    assert session.params_revision == 3
    assert session.params_update_pending is True
    assert session.warnings == _SESSION_WARNINGS


async def test_resume_raises_one_warning_per_session_warning_async() -> None:
    client = AsyncLiveClient(RecordingAsyncTransport(_warned_session_payload()))

    with pytest.warns(UserWarning) as record:
        session = await client.resume("session-1", params_revision=3)

    assert [str(item.message) for item in record] == _SESSION_WARNINGS
    assert all(item.filename == __file__ for item in record)
    assert session.warnings == _SESSION_WARNINGS


async def test_a_session_without_warnings_is_silent_on_resume() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        LiveClient(RecordingSyncTransport(_live_session_payload())).resume("session-1")
        await AsyncLiveClient(RecordingAsyncTransport(_live_session_payload())).resume("session-1")


async def test_session_reads_and_pause_raise_no_warning() -> None:
    warned = _warned_session_payload()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sync_get = LiveClient(RecordingSyncTransport(warned)).get_session("session-1")
        sync_list = LiveClient(RecordingSyncTransport([warned])).list_sessions()
        sync_pause = LiveClient(RecordingSyncTransport(warned)).pause("session-1")
        sync_close = LiveClient(RecordingSyncTransport(warned)).close_positions("session-1")
        async_get = await AsyncLiveClient(RecordingAsyncTransport(warned)).get_session("session-1")
        async_list = await AsyncLiveClient(RecordingAsyncTransport([warned])).list_sessions()
        async_pause = await AsyncLiveClient(RecordingAsyncTransport(warned)).pause("session-1")
        async_close = await AsyncLiveClient(RecordingAsyncTransport(warned)).close_positions("session-1")

    for session in (sync_get, sync_list[0], sync_pause, sync_close, async_get, async_list[0], async_pause, async_close):
        assert session.warnings == _SESSION_WARNINGS


_RUN_WARNINGS = ["Training default applied: epochs=100", 'Training default applied: feature_list=["close"]']


def _warned_pipeline_payload() -> dict[str, object]:
    return {**_pipeline_payload(), "warnings": list(_RUN_WARNINGS)}


_SYNC_RUN_CALLS: list[tuple[str, Callable[[PipelineClient], Any]]] = [
    ("start_training", lambda client: client.start_training(model_name="model-a")),
    ("start_validation", lambda client: client.start_validation(model_version_id="model-1")),
    ("get_run", lambda client: client.get_run("run-1")),
    ("cancel_run", lambda client: client.cancel_run("run-1")),
    ("materialize_predictions", lambda client: client.materialize_predictions(model_version_id="model-1")),
]
_ASYNC_RUN_CALLS: list[tuple[str, Callable[[AsyncPipelineClient], Any]]] = [
    ("start_training", lambda client: client.start_training(model_name="model-a")),
    ("start_validation", lambda client: client.start_validation(model_version_id="model-1")),
    ("get_run", lambda client: client.get_run("run-1")),
    ("cancel_run", lambda client: client.cancel_run("run-1")),
    ("materialize_predictions", lambda client: client.materialize_predictions(model_version_id="model-1")),
]


def test_pipeline_methods_returning_one_run_raise_one_warning_per_entry_sync() -> None:
    for name, call in _SYNC_RUN_CALLS:
        client = PipelineClient(RecordingSyncTransport(_warned_pipeline_payload()))

        with pytest.warns(UserWarning) as record:
            run = call(client)

        assert [str(item.message) for item in record] == _RUN_WARNINGS, name
        assert all(item.filename == __file__ for item in record), name
        assert run.warnings == _RUN_WARNINGS, name


async def test_pipeline_methods_returning_one_run_raise_one_warning_per_entry_async() -> None:
    for name, call in _ASYNC_RUN_CALLS:
        client = AsyncPipelineClient(RecordingAsyncTransport(_warned_pipeline_payload()))

        with pytest.warns(UserWarning) as record:
            run = await call(client)

        assert [str(item.message) for item in record] == _RUN_WARNINGS, name
        assert all(item.filename == __file__ for item in record), name
        assert run.warnings == _RUN_WARNINGS, name


def test_list_runs_raises_no_warning() -> None:
    sync_client = PipelineClient(RecordingSyncTransport([_warned_pipeline_payload()]))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        runs = sync_client.list_runs()

    assert runs[0].warnings == _RUN_WARNINGS


async def test_list_runs_raises_no_warning_async() -> None:
    async_client = AsyncPipelineClient(RecordingAsyncTransport([_warned_pipeline_payload()]))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        runs = await async_client.list_runs()

    assert runs[0].warnings == _RUN_WARNINGS


async def test_a_run_without_warnings_is_silent() -> None:
    sync_client = PipelineClient(RecordingSyncTransport(_pipeline_payload()))
    async_client = AsyncPipelineClient(RecordingAsyncTransport(_pipeline_payload()))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _name, sync_call in _SYNC_RUN_CALLS:
            assert sync_call(sync_client).warnings == []
        for _name, async_call in _ASYNC_RUN_CALLS:
            assert (await async_call(async_client)).warnings == []


def test_pipeline_run_response_defaults_to_no_warnings() -> None:
    run = PipelineRunResponse(id="run-1", pipeline_type="training", status="RUNNING", created_by="sdk-test")

    assert run.warnings == []
    assert PipelineRunResponse(**_pipeline_payload()).warnings == []  # type: ignore[arg-type]
    assert PipelineRunResponse(**_warned_pipeline_payload()).warnings == _RUN_WARNINGS  # type: ignore[arg-type]


# ── label sets client ───────────────────────────────────────────────────────

_LABEL_BASE_URL = "http://cadlag.test"
_VERIFY_PATH = "/api/v1/label-sets/versions/label-version-1/verify"


def _label_config() -> ClientConfig:
    # The tests that use it list every request sent, so the version check's own read is off.
    return ClientConfig(
        base_url=_LABEL_BASE_URL,
        connect_timeout=2.0,
        read_timeout=30.0,
        write_timeout=7.0,
        check_server_version=False,
    )


def _label_handler(
    seen: list[httpx.Request], status_code: int = 200, body: Any = None
) -> Callable[[httpx.Request], httpx.Response]:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status_code, json=_label_verify_payload() if body is None else body)

    return handle


def _label_sync_transport(config: ClientConfig, handler: Callable[[httpx.Request], httpx.Response]) -> SyncTransport:
    transport = SyncTransport(config)
    transport._client = httpx.Client(
        base_url=config.base_url, timeout=_build_timeout(config), transport=httpx.MockTransport(handler)
    )
    return transport


def _label_async_transport(config: ClientConfig, handler: Callable[[httpx.Request], httpx.Response]) -> AsyncTransport:
    transport = AsyncTransport(config)
    transport._client = httpx.AsyncClient(
        base_url=config.base_url, timeout=_build_timeout(config), transport=httpx.MockTransport(handler)
    )
    return transport


def test_label_set_verify_read_timeout_override_reaches_the_request_sync() -> None:
    seen: list[httpx.Request] = []
    config = _label_config()

    result = LabelSetsClient(_label_sync_transport(config, _label_handler(seen))).verify(
        "label-version-1", read_timeout=600.0
    )

    assert result.match is True
    assert [(r.method, r.url.path) for r in seen] == [("POST", _VERIFY_PATH)]
    assert seen[0].extensions["timeout"] == {"connect": 2.0, "read": 600.0, "write": 7.0, "pool": 2.0}
    assert "read_timeout" not in seen[0].url.params


async def test_label_set_verify_read_timeout_override_reaches_the_request_async() -> None:
    seen: list[httpx.Request] = []
    config = _label_config()

    result = await AsyncLabelSetsClient(_label_async_transport(config, _label_handler(seen))).verify(
        "label-version-1", read_timeout=600.0
    )

    assert result.match is True
    assert [(r.method, r.url.path) for r in seen] == [("POST", _VERIFY_PATH)]
    assert seen[0].extensions["timeout"] == {"connect": 2.0, "read": 600.0, "write": 7.0, "pool": 2.0}


def test_label_set_verify_without_an_override_uses_the_configured_read_timeout() -> None:
    seen: list[httpx.Request] = []
    config = _label_config()

    LabelSetsClient(_label_sync_transport(config, _label_handler(seen))).verify("label-version-1")

    assert [r.extensions["timeout"] for r in seen] == [{"connect": 2.0, "read": 30.0, "write": 7.0, "pool": 2.0}]


def test_label_set_status_conflict_raises_conflict_error() -> None:
    detail = "Cannot archive label set version 'label-version-1': listed by models 'model_1' (REGISTERED)."
    body = {"error": "Conflict", "detail": detail, "request_id": None}
    transport = _label_sync_transport(_label_config(), _label_handler([], 409, body))

    with pytest.raises(ConflictError) as exc_info:
        LabelSetsClient(transport).update_status("label-version-1", "ARCHIVED")

    assert exc_info.value.status_code == 409
    assert str(exc_info.value) == detail


async def test_label_set_status_conflict_raises_conflict_error_async() -> None:
    detail = "Cannot archive label set version 'label-version-1': listed by models 'model_1' (REGISTERED)."
    body = {"error": "Conflict", "detail": detail, "request_id": None}
    transport = _label_async_transport(_label_config(), _label_handler([], 409, body))

    with pytest.raises(ConflictError) as exc_info:
        await AsyncLabelSetsClient(transport).update_status("label-version-1", "ARCHIVED")

    assert exc_info.value.status_code == 409
    assert str(exc_info.value) == detail


def test_label_set_verify_unknown_version_raises_not_found_error() -> None:
    body = {"error": "ResourceNotFound", "detail": "Label set version 'x' not found", "request_id": None}
    transport = _label_sync_transport(_label_config(), _label_handler([], 404, body))

    with pytest.raises(NotFoundError) as exc_info:
        LabelSetsClient(transport).verify("label-version-1")

    assert exc_info.value.status_code == 404


def test_label_verify_response_parses_a_null_max_abs_diff_for_a_class_column() -> None:
    result = LabelVerifyResponse.model_validate(
        {
            "match": False,
            "columns": {
                "y": {"differing_rows": 2, "max_abs_diff": 2.0},
                "cls": {"differing_rows": 1, "max_abs_diff": None},
            },
        }
    )

    assert result.match is False
    assert result.columns["cls"] == LabelVerifyColumnResponse(differing_rows=1, max_abs_diff=None)
    assert result.columns["y"].max_abs_diff == 2.0


# ── data client: typed ingest ───────────────────────────────────────────────

_INGEST_PATH = "/api/v1/data/ingest"
_FULL_INGEST_ARGUMENTS: dict[str, Any] = {
    "source": "csv",
    "source_id": "local",
    "symbol": "EURUSD",
    "interval": "D1",
    "start_date": "2025-01-01",
    "end_date": "2025-01-31",
    "dataset_id": "dataset-1",
    "dataset_name": "bars",
    "file_path": "/data/bars.csv",
    "provider": "mt5",
    "on_existing": "keep",
}
_AFFECTED_VERSIONS: list[dict[str, object]] = [
    {"dataset_version_id": "v-1", "version_tag": "snap-a", "start_date": "2025-01-01", "end_date": "2025-06-30"},
    {"dataset_version_id": "v-2", "version_tag": "snap-b", "start_date": "2025-02-01", "end_date": "2025-03-31"},
]


def _ingest_result_payload(**overrides: object) -> dict[str, object]:
    return {**_ingest_payload(), **overrides}


def _minimal_ingest(client: Any, **overrides: Any) -> Any:
    return client.ingest(source="csv", source_id="local", symbol="EURUSD", interval="D1", **overrides)


def test_data_ingest_sends_its_typed_arguments_and_omits_unset_ones() -> None:
    transport = RecordingSyncTransport(_ingest_payload())
    client = DataClient(transport)

    client.ingest(**_FULL_INGEST_ARGUMENTS)
    _minimal_ingest(client)

    assert transport.calls == [
        ("POST", _INGEST_PATH, {"json": _FULL_INGEST_ARGUMENTS}),
        (
            "POST",
            _INGEST_PATH,
            {
                "json": {
                    "source": "csv",
                    "source_id": "local",
                    "symbol": "EURUSD",
                    "interval": "D1",
                    "on_existing": "keep",
                }
            },
        ),
    ]


async def test_data_ingest_sends_its_typed_arguments_and_omits_unset_ones_async() -> None:
    transport = RecordingAsyncTransport(_ingest_payload())
    client = AsyncDataClient(transport)

    await client.ingest(**_FULL_INGEST_ARGUMENTS)
    await _minimal_ingest(client)

    assert transport.calls == [
        ("POST", _INGEST_PATH, {"json": _FULL_INGEST_ARGUMENTS}),
        (
            "POST",
            _INGEST_PATH,
            {
                "json": {
                    "source": "csv",
                    "source_id": "local",
                    "symbol": "EURUSD",
                    "interval": "D1",
                    "on_existing": "keep",
                }
            },
        ),
    ]


def test_data_ingest_sends_datetime_bounds_as_iso_strings() -> None:
    transport = RecordingSyncTransport(_ingest_payload())
    sydney = timezone(timedelta(hours=10))

    _minimal_ingest(
        DataClient(transport),
        on_existing="replace",
        replace_start=datetime(2025, 3, 1, tzinfo=UTC),
        replace_end=datetime(2025, 3, 2, 10, tzinfo=sydney),
    )
    _minimal_ingest(
        DataClient(transport),
        on_existing="replace",
        replace_start="2025-03-01T00:00:00Z",
        replace_end=datetime(2025, 3, 2),
    )

    assert [call[2]["json"]["replace_start"] for call in transport.calls] == [
        "2025-03-01T00:00:00+00:00",
        "2025-03-01T00:00:00Z",
    ]
    assert [call[2]["json"]["replace_end"] for call in transport.calls] == [
        "2025-03-02T10:00:00+10:00",
        "2025-03-02T00:00:00",
    ]
    assert {call[2]["json"]["on_existing"] for call in transport.calls} == {"replace"}


def _data_handler(
    seen: list[httpx.Request], status_code: int = 200, body: Any = None
) -> Callable[[httpx.Request], httpx.Response]:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status_code, json=_ingest_payload() if body is None else body)

    return handle


def test_data_ingest_read_timeout_override_reaches_the_request_sync() -> None:
    seen: list[httpx.Request] = []
    transport = _label_sync_transport(_label_config(), _data_handler(seen))

    result = _minimal_ingest(DataClient(transport), read_timeout=900.0)

    assert result.rows_ingested == 10
    assert [(r.method, r.url.path) for r in seen] == [("POST", _INGEST_PATH)]
    assert seen[0].extensions["timeout"] == {"connect": 2.0, "read": 900.0, "write": 7.0, "pool": 2.0}
    assert "read_timeout" not in seen[0].url.params
    assert "read_timeout" not in json.loads(seen[0].content)


async def test_data_ingest_read_timeout_override_reaches_the_request_async() -> None:
    seen: list[httpx.Request] = []
    transport = _label_async_transport(_label_config(), _data_handler(seen))

    result = await _minimal_ingest(AsyncDataClient(transport), read_timeout=900.0)

    assert result.rows_ingested == 10
    assert [(r.method, r.url.path) for r in seen] == [("POST", _INGEST_PATH)]
    assert seen[0].extensions["timeout"] == {"connect": 2.0, "read": 900.0, "write": 7.0, "pool": 2.0}
    assert "read_timeout" not in json.loads(seen[0].content)


def test_data_ingest_without_an_override_uses_the_configured_read_timeout() -> None:
    seen: list[httpx.Request] = []
    transport = _label_sync_transport(_label_config(), _data_handler(seen))

    _minimal_ingest(DataClient(transport))

    assert [r.extensions["timeout"] for r in seen] == [{"connect": 2.0, "read": 30.0, "write": 7.0, "pool": 2.0}]


_CONFLICT_PAYLOAD = _ingest_result_payload(
    value_conflicts=3, value_conflict_examples=["2025-01-02T00:00:00Z", "2025-01-03T00:00:00Z"]
)


def test_data_ingest_warns_on_value_conflicts_with_the_count_examples_and_the_replace_hint() -> None:
    client = DataClient(RecordingSyncTransport(_CONFLICT_PAYLOAD))

    with pytest.warns(UserWarning) as record:
        result = _minimal_ingest(client)

    assert result.value_conflicts == 3
    assert len(record) == 1
    message = str(record[0].message)
    assert "3 offered bar(s)" in message
    assert "2025-01-02T00:00:00+00:00" in message
    assert "2025-01-03T00:00:00+00:00" in message
    assert 'on_existing="replace"' in message
    assert record[0].filename == __file__


async def test_data_ingest_warns_on_value_conflicts_with_the_count_examples_and_the_replace_hint_async() -> None:
    client = AsyncDataClient(RecordingAsyncTransport(_CONFLICT_PAYLOAD))

    with pytest.warns(UserWarning) as record:
        await _minimal_ingest(client)

    message = str(record[0].message)
    assert len(record) == 1
    assert "3 offered bar(s)" in message
    assert "2025-01-02T00:00:00+00:00" in message
    assert 'on_existing="replace"' in message


def test_data_ingest_warns_on_affected_dataset_versions_with_their_tags() -> None:
    client = DataClient(RecordingSyncTransport(_ingest_result_payload(affected_dataset_versions=_AFFECTED_VERSIONS)))

    with pytest.warns(UserWarning) as record:
        result = _minimal_ingest(client)

    assert [v.version_tag for v in result.affected_dataset_versions] == ["snap-a", "snap-b"]
    assert len(record) == 1
    message = str(record[0].message)
    assert "2 frozen dataset version(s): snap-a, snap-b" in message
    assert "were not changed" in message
    assert "re-freeze uses the new bars" in message


def test_data_ingest_warns_when_questdb_pending() -> None:
    client = DataClient(RecordingSyncTransport(_ingest_result_payload(questdb_pending=True)))

    with pytest.warns(UserWarning) as record:
        result = _minimal_ingest(client)

    assert result.questdb_pending is True
    assert len(record) == 1
    message = str(record[0].message)
    assert "replace succeeded and reads are correct" in message
    assert "next ingest of that symbol and interval" in message
    assert "at restart" in message
    assert "cadlag maintenance resync-questdb" in message
    assert 'source="questdb"' in message
    assert "in whole or in part" in message


def test_data_ingest_raises_its_warnings_in_order() -> None:
    payload = _ingest_result_payload(
        value_conflicts=1,
        value_conflict_examples=["2025-01-02T00:00:00Z"],
        affected_dataset_versions=_AFFECTED_VERSIONS,
        questdb_pending=True,
    )

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _minimal_ingest(DataClient(RecordingSyncTransport(payload)))

    messages = [str(entry.message) for entry in record]
    assert len(messages) == 3
    assert "offered bar(s)" in messages[0]
    assert "frozen dataset version(s)" in messages[1]
    assert "QuestDB has not caught up" in messages[2]


def test_data_ingest_without_conflicts_affected_versions_or_pending_is_silent() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = _minimal_ingest(DataClient(RecordingSyncTransport(_ingest_payload())))

    assert result.value_conflicts == 0
    assert result.affected_dataset_versions == []
    assert result.questdb_pending is False


async def test_data_ingest_without_conflicts_affected_versions_or_pending_is_silent_async() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = await _minimal_ingest(AsyncDataClient(RecordingAsyncTransport(_ingest_payload())))

    assert result.rows_ingested == 10


_LOCK_BUSY = {"error": "Conflict", "detail": "OHLCV lock busy: raise ohlcv.lock_wait_seconds", "request_id": None}


def test_a_409_from_ingest_raises_conflict_error() -> None:
    transport = _label_sync_transport(_label_config(), _data_handler([], 409, _LOCK_BUSY))

    with pytest.raises(ConflictError) as exc_info:
        _minimal_ingest(DataClient(transport))

    assert exc_info.value.status_code == 409
    assert "ohlcv.lock_wait_seconds" in str(exc_info.value)


async def test_a_409_from_ingest_raises_conflict_error_async() -> None:
    transport = _label_async_transport(_label_config(), _data_handler([], 409, _LOCK_BUSY))

    with pytest.raises(ConflictError) as exc_info:
        await _minimal_ingest(AsyncDataClient(transport))

    assert exc_info.value.status_code == 409


def test_ingest_result_response_parses_the_ingest_result_fields_and_has_no_provider_conflicts() -> None:
    result = IngestResultResponse.model_validate(
        _ingest_result_payload(
            on_existing="replace",
            value_conflict_examples=["2025-01-02T00:00:00Z"],
            replaced=3,
            unchanged=4,
            removed=1,
            inserted=5,
            prior_content_uri="/lake/ohlcv_replaced/ref.parquet",
            questdb_pending=True,
            affected_dataset_versions=_AFFECTED_VERSIONS,
        )
    )

    assert result.on_existing == "replace"
    assert result.value_conflict_examples == [datetime(2025, 1, 2, tzinfo=UTC)]
    assert (result.replaced, result.unchanged, result.removed, result.inserted) == (3, 4, 1, 5)
    assert result.prior_content_uri == "/lake/ohlcv_replaced/ref.parquet"
    assert result.questdb_pending is True
    assert result.affected_dataset_versions[0].dataset_version_id == "v-1"
    assert result.affected_dataset_versions[1].end_date == "2025-03-31"
    assert "provider_conflicts" not in IngestResultResponse.model_fields
    assert not hasattr(result, "provider_conflicts")
    # A bare result has the replace fields at their defaults.
    bare = IngestResultResponse.model_validate(_ingest_payload())
    assert (bare.value_conflicts, bare.replaced, bare.prior_content_uri, bare.affected_dataset_versions) == (
        0,
        0,
        None,
        [],
    )


# ── revisions: refusals through the transport ───────────────────────────────

_STALE = "revision 2 is not the current revision 3 of strategy version strategy-1"
_NOT_PAUSED = "session session-1 is RUNNING; only a PAUSED session can resume"
_REFUSED_REBUILD = "strategy version strategy-1 is RETIRED and cannot start a chain"
_MISSING_REVISION = (
    "strategy version strategy-1 trades values that differ from validated run run-1; send its current revision 3"
)


def _error_body(detail: str) -> dict[str, object]:
    return {"error": "Error", "detail": detail, "request_id": None}


_RESUME_REFUSALS: list[tuple[int, dict[str, object], type[CadlagError], str]] = [
    (409, _error_body(_STALE), ConflictError, _STALE),
    (409, _error_body(_NOT_PAUSED), ConflictError, _NOT_PAUSED),
    (404, _error_body("no running chain for session session-1"), NotFoundError, "Resource not found"),
    (422, _error_body(_REFUSED_REBUILD), ValidationError, _REFUSED_REBUILD),
]
_RESUME_REFUSAL_IDS = ["stale-revision-409", "not-paused-409", "no-running-chain-404", "refused-rebuild-422"]


@pytest.mark.parametrize(("status", "body", "error_type", "message"), _RESUME_REFUSALS, ids=_RESUME_REFUSAL_IDS)
def test_resume_refusals_map_to_sdk_errors_sync(
    status: int, body: dict[str, object], error_type: type[CadlagError], message: str
) -> None:
    seen: list[httpx.Request] = []
    client = LiveClient(_label_sync_transport(_label_config(), _label_handler(seen, status, body)))

    with pytest.raises(error_type) as exc_info:
        client.resume("session-1", params_revision=2)

    assert str(exc_info.value) == message
    assert exc_info.value.status_code == status
    assert exc_info.value.response == body
    assert [(r.method, r.url.path, json.loads(r.content)) for r in seen] == [
        ("POST", _RESUME_PATH, {"params_revision": 2})
    ]


@pytest.mark.parametrize(("status", "body", "error_type", "message"), _RESUME_REFUSALS, ids=_RESUME_REFUSAL_IDS)
async def test_resume_refusals_map_to_sdk_errors_async(
    status: int, body: dict[str, object], error_type: type[CadlagError], message: str
) -> None:
    seen: list[httpx.Request] = []
    client = AsyncLiveClient(_label_async_transport(_label_config(), _label_handler(seen, status, body)))

    with pytest.raises(error_type) as exc_info:
        await client.resume("session-1")

    assert str(exc_info.value) == message
    assert exc_info.value.status_code == status
    assert [(r.method, r.url.path, r.content) for r in seen] == [("POST", _RESUME_PATH, b"")]


_CLOSE_POSITIONS_PATH = "/api/v1/live/sessions/session-1/close-positions"
_CLOSE_REFUSALS: list[tuple[int, dict[str, object], type[CadlagError], str]] = [
    (
        409,
        _error_body("session session-1 has a running chain; stop the deployment"),
        ConflictError,
        "session session-1 has a running chain; stop the deployment",
    ),
    (404, _error_body("session not found: session-1"), NotFoundError, "Resource not found"),
]
_CLOSE_REFUSAL_IDS = ["refused-409", "unknown-session-404"]


@pytest.mark.parametrize(("status", "body", "error_type", "message"), _CLOSE_REFUSALS, ids=_CLOSE_REFUSAL_IDS)
def test_close_positions_refusals_map_to_sdk_errors_sync(
    status: int, body: dict[str, object], error_type: type[CadlagError], message: str
) -> None:
    seen: list[httpx.Request] = []
    client = LiveClient(_label_sync_transport(_label_config(), _label_handler(seen, status, body)))

    with pytest.raises(error_type) as exc_info:
        client.close_positions("session-1")

    assert str(exc_info.value) == message
    assert exc_info.value.status_code == status
    assert exc_info.value.response == body
    assert [(r.method, r.url.path, r.content) for r in seen] == [("POST", _CLOSE_POSITIONS_PATH, b"")]


@pytest.mark.parametrize(("status", "body", "error_type", "message"), _CLOSE_REFUSALS, ids=_CLOSE_REFUSAL_IDS)
async def test_close_positions_refusals_map_to_sdk_errors_async(
    status: int, body: dict[str, object], error_type: type[CadlagError], message: str
) -> None:
    seen: list[httpx.Request] = []
    client = AsyncLiveClient(_label_async_transport(_label_config(), _label_handler(seen, status, body)))

    with pytest.raises(error_type) as exc_info:
        await client.close_positions("session-1")

    assert str(exc_info.value) == message
    assert exc_info.value.status_code == status
    assert [(r.method, r.url.path) for r in seen] == [("POST", _CLOSE_POSITIONS_PATH)]


def _slow_call_requests(seen: list[httpx.Request]) -> Callable[[httpx.Request], httpx.Response]:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        payload = (
            _deployment_payload() if request.url.path.startswith("/api/v1/deployments") else _live_session_payload()
        )
        return httpx.Response(200, json=payload)

    return handle


_EXPECTED_TIMEOUT = {"connect": 2.0, "read": 120.0, "write": 7.0, "pool": 2.0}
_CONFIGURED_TIMEOUT = {"connect": 2.0, "read": 30.0, "write": 7.0, "pool": 2.0}


def test_stop_remove_chain_and_close_positions_pass_a_read_timeout_sync() -> None:
    seen: list[httpx.Request] = []
    transport = _label_sync_transport(_label_config(), _slow_call_requests(seen))

    DeploymentsClient(transport).stop("deployment-1", read_timeout=120.0)
    DeploymentsClient(transport).remove_chain("deployment-1", "chain-a", read_timeout=120.0)
    LiveClient(transport).close_positions("session-1", read_timeout=120.0)
    DeploymentsClient(transport).stop("deployment-1")
    DeploymentsClient(transport).remove_chain("deployment-1", "chain-a")
    LiveClient(transport).close_positions("session-1")

    # The override replaces the read timeout of its call alone; with none the configured one applies, and the
    # override never reaches the URL.
    assert [r.extensions["timeout"] for r in seen] == [_EXPECTED_TIMEOUT] * 3 + [_CONFIGURED_TIMEOUT] * 3
    assert all("read_timeout" not in r.url.params for r in seen)


async def test_stop_remove_chain_and_close_positions_pass_a_read_timeout_async() -> None:
    seen: list[httpx.Request] = []
    transport = _label_async_transport(_label_config(), _slow_call_requests(seen))

    await AsyncDeploymentsClient(transport).stop("deployment-1", read_timeout=120.0)
    await AsyncDeploymentsClient(transport).remove_chain("deployment-1", "chain-a", read_timeout=120.0)
    await AsyncLiveClient(transport).close_positions("session-1", read_timeout=120.0)
    await AsyncDeploymentsClient(transport).stop("deployment-1")
    await AsyncDeploymentsClient(transport).remove_chain("deployment-1", "chain-a")
    await AsyncLiveClient(transport).close_positions("session-1")

    assert [r.extensions["timeout"] for r in seen] == [_EXPECTED_TIMEOUT] * 3 + [_CONFIGURED_TIMEOUT] * 3
    assert all("read_timeout" not in r.url.params for r in seen)


_START_REFUSALS: list[tuple[int, dict[str, object], type[CadlagError], str]] = [
    (422, _error_body(_MISSING_REVISION), ValidationError, _MISSING_REVISION),
    (409, _error_body(_STALE), ConflictError, _STALE),
]
_START_REFUSAL_IDS = ["missing-revision-422", "stale-revision-409"]


@pytest.mark.parametrize(("status", "body", "error_type", "message"), _START_REFUSALS, ids=_START_REFUSAL_IDS)
def test_start_refusals_map_to_sdk_errors_sync(
    status: int, body: dict[str, object], error_type: type[CadlagError], message: str
) -> None:
    client = DeploymentsClient(_label_sync_transport(_label_config(), _label_handler([], status, body)))

    with pytest.raises(error_type) as created:
        client.create(strategy_version_id="strategy-1", mode="paper", params_revision=2)
    with pytest.raises(error_type) as added:
        client.add_chain("deployment-1", strategy_version_id="strategy-1", params_revision=2)

    for exc_info in (created, added):
        assert str(exc_info.value) == message
        assert exc_info.value.status_code == status
        assert exc_info.value.response == body


@pytest.mark.parametrize(("status", "body", "error_type", "message"), _START_REFUSALS, ids=_START_REFUSAL_IDS)
async def test_start_refusals_map_to_sdk_errors_async(
    status: int, body: dict[str, object], error_type: type[CadlagError], message: str
) -> None:
    client = AsyncDeploymentsClient(_label_async_transport(_label_config(), _label_handler([], status, body)))

    with pytest.raises(error_type) as created:
        await client.create(strategy_version_id="strategy-1", mode="paper", params_revision=2)
    with pytest.raises(error_type) as added:
        await client.add_chain("deployment-1", strategy_version_id="strategy-1", params_revision=2)

    for exc_info in (created, added):
        assert str(exc_info.value) == message
        assert exc_info.value.status_code == status


def test_deployment_and_session_models_read_the_status_reason() -> None:
    reason = "RuntimeError: adapter connect failed"
    chain = {"chain_id": "chain-a", "status": "ERROR", "status_reason": reason}
    deployment = {**_deployment_payload(), "status_reason": reason, "chains": [chain]}
    session = {**_live_session_payload(), "status_reason": reason}

    read = DeploymentsClient(RecordingSyncTransport(deployment)).get("deployment-1")
    # A v1.1.x server sends no reason.
    older = DeploymentsClient(RecordingSyncTransport(_deployment_payload())).get("deployment-1")

    assert (read.status_reason, read.chains[0].status_reason) == (reason, reason)
    assert (older.status_reason, older.chains[0].status_reason) == (None, None)
    assert LiveClient(RecordingSyncTransport(session)).get_session("session-1").status_reason == reason
    assert LiveClient(RecordingSyncTransport(_live_session_payload())).get_session("session-1").status_reason is None
