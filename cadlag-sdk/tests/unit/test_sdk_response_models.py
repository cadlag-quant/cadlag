# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for SDK response DTO parsing."""

from __future__ import annotations

from typing import Any

from cadlag_sdk.client.models import (
    BacktestResultResponse,
    DatasetResponse,
    DeploymentChainResponse,
    DeploymentResponse,
    FeatureSetVersionResponse,
    FillResponse,
    LabelSetVersionResponse,
    LiveSessionResponse,
    ModelArtifactResponse,
    OrderResponse,
    PipelineRunResponse,
    PositionResponse,
    PromotionEligibilityResponse,
    SDKModel,
    StrategyVersionResponse,
)


def _strategy_payload() -> dict[str, object]:
    return {
        "id": "strategy-1",
        "strategy_name": "momentum",
        "version_tag": "v1",
        "model_versions": ["model-1"],
        "status": "VALIDATED",
        "symbol": "EURUSD",
        "timeframes": [60],
        "data_source_requirements": [{"type": "ohlcv"}],
        "adapter_class": "MomentumStrategy",
        "initial_cash": 10000.0,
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


def test_strategy_and_backtest_payloads_parse() -> None:
    strategy = StrategyVersionResponse.model_validate(_strategy_payload())
    backtest = BacktestResultResponse.model_validate(_backtest_payload())

    assert strategy.strategy_name == "momentum"
    assert strategy.model_versions == ["model-1"]
    assert backtest.total_trades == 42
    assert backtest.bindings["strategy_version_id"] == "strategy-1"


def test_backtest_response_parses_run_settings() -> None:
    settings = {"schema_version": 1, "parameters": {"threshold": 0.5}, "fill_applied": False}

    recorded = BacktestResultResponse.model_validate({**_backtest_payload(), "run_settings": settings})
    not_recorded = BacktestResultResponse.model_validate(_backtest_payload())

    assert recorded.run_settings == settings
    assert not_recorded.run_settings is None


def test_model_response_parses_model_hash() -> None:
    payload = {
        "id": "model-1",
        "version_tag": "cnnlstm_v1",
        "framework": "pytorch",
        "model_path": "/models/cnnlstm_v1",
        "status": "VALIDATED",
        "feature_hash": "names-hash",
        "config_json": {"model_file": "model.pt"},
    }

    stored = ModelArtifactResponse.model_validate({**payload, "model_hash": "a" * 64})
    unstored = ModelArtifactResponse.model_validate(payload)

    assert stored.model_hash == "a" * 64
    assert unstored.model_hash is None


def test_dataset_alias_position_and_nested_deployment_parse() -> None:
    dataset = DatasetResponse.model_validate(
        {
            "id": "dataset-1",
            "name": "eurusd-bars",
            "symbol": "EURUSD",
            "data_type": "ohlcv",
            "schema_json": {"columns": ["open", "close"]},
        },
    )
    position = PositionResponse.model_validate(
        {
            "symbol": "EURUSD",
            "quantity": 1000.0,
            "avg_price": 1.09,
            "current_price": 1.1,
            "unrealized_pnl": 10.0,
            "side": "long",
        },
    )
    deployment = DeploymentResponse.model_validate(
        {
            "id": "deployment-1",
            "mode": "paper",
            "status": "RUNNING",
            "deployment_type": "multi",
            "chain_count": 2,
            "broker": "paper",
            "chains": [
                {
                    "chain_id": "chain-a",
                    "strategy_version_id": "strategy-1",
                    "session_id": "session-1",
                    "status": "RUNNING",
                    "initial_cash": 10000.0,
                },
                {
                    "chain_id": "chain-b",
                    "strategy_version_id": "strategy-2",
                    "session_id": "session-2",
                    "status": "RUNNING",
                    "initial_cash": 5000.0,
                },
            ],
        },
    )

    assert dataset.schema_ == {"columns": ["open", "close"]}
    assert position.current_price == 1.1
    assert deployment.chains[1].chain_id == "chain-b"


def test_deployment_chain_response_reads_warnings_and_defines_no_warning_field() -> None:
    chain = DeploymentChainResponse.model_validate(
        {"chain_id": "chain-a", "status": "RUNNING", "warnings": ["first", "second"]}
    )
    plain = DeploymentChainResponse.model_validate({"chain_id": "chain-b", "status": "RUNNING"})

    assert chain.warnings == ["first", "second"]
    assert plain.warnings == []
    assert "warning" not in DeploymentChainResponse.model_fields
    assert "warnings" in DeploymentChainResponse.model_fields


def test_live_session_response_reads_the_parameter_fields() -> None:
    session = LiveSessionResponse.model_validate(
        {
            **_live_session_payload(),
            "params_revision": 3,
            "params_update_pending": True,
            "warnings": ["values differ from the validated run"],
        }
    )

    assert session.params_revision == 3
    assert session.params_update_pending is True
    assert session.warnings == ["values differ from the validated run"]


def test_live_session_response_of_a_session_with_no_record() -> None:
    session = LiveSessionResponse.model_validate({**_live_session_payload(), "params_revision": None})
    bare = LiveSessionResponse.model_validate(_live_session_payload())

    assert session.params_revision is None
    for response in (session, bare):
        assert response.params_revision is None
        assert response.params_update_pending is False
        assert response.warnings == []


def test_strategy_version_response_reads_params_revision() -> None:
    revised = StrategyVersionResponse.model_validate(
        {**_strategy_payload(), "params_revision": 4, "parameter_status": "differs_from_validated"}
    )
    plain = StrategyVersionResponse.model_validate(_strategy_payload())

    assert revised.params_revision == 4
    assert revised.parameter_status == "differs_from_validated"
    assert plain.params_revision == 0


def test_prediction_materialization_pipeline_run_parse() -> None:
    run = PipelineRunResponse.model_validate(
        {
            "id": "22222222-2222-2222-2222-222222222222",
            "pipeline_type": "prediction_materialization",
            "status": "RUNNING",
            "config": {"model_version_id": "model-1"},
            "result": None,
            "error": None,
            "started_at": "2026-02-01T00:00:00Z",
            "completed_at": None,
            "created_by": "sdk-test",
            "created_at": "2026-02-01T00:00:00Z",
            "updated_at": "2026-02-01T00:00:01Z",
            "stages": [{"name": "materialize", "status": "RUNNING"}],
            "progress": 0.5,
            "current_stage": "materialize",
        },
    )

    assert run.pipeline_type == "prediction_materialization"
    assert run.current_stage == "materialize"


def test_pipeline_run_response_reads_feature_set_version_id_and_defaults_it_to_none() -> None:
    payload = {
        "id": "run-1",
        "pipeline_type": "prediction_materialization",
        "status": "FAILED",
        "created_by": "sdk-test",
    }

    named = PipelineRunResponse.model_validate({**payload, "feature_set_version_id": "features-1"})

    assert named.feature_set_version_id == "features-1"
    assert (
        PipelineRunResponse.model_validate({**payload, "feature_set_version_id": None}).feature_set_version_id is None
    )
    # A platform of an earlier release sends no such field.
    assert PipelineRunResponse.model_validate(payload).feature_set_version_id is None


def test_order_response_has_a_stop_loss_and_no_take_profit() -> None:
    assert "stop_loss" in OrderResponse.model_fields
    assert "take_profit" not in OrderResponse.model_fields


def test_order_response_reads_broker_metadata() -> None:
    payload = {
        "order_id": "order-1",
        "timestamp": "2026-02-01T00:00:00Z",
        "symbol": "EURUSD",
        "direction": "BUY",
        "quantity": 1.0,
        "order_type": "MARKET",
        "status": "REJECTED",
        "strategy_version_id": "strategy-1",
        "tag": "entry",
        "created_at": "2026-02-01T00:00:00Z",
        "updated_at": "2026-02-01T00:00:00Z",
    }

    assert OrderResponse.model_validate(payload).broker_metadata is None
    order = OrderResponse.model_validate({**payload, "broker_metadata": {"rejection": "no money"}})
    assert order.broker_metadata == {"rejection": "no money"}


def test_fill_response_reads_financing_fee_and_defaults_it_to_zero() -> None:
    payload = {
        "fill_id": "fill-1",
        "order_id": "order-1",
        "timestamp": "2026-02-01T00:00:00Z",
        "fill_price": 1.1,
        "quantity": 1.0,
        "commission": 0.7,
        "slippage_bps": 0.0,
    }

    assert FillResponse.model_validate(payload).financing_fee == 0.0
    assert FillResponse.model_validate({**payload, "financing_fee": 1.3}).financing_fee == 1.3


def test_feature_set_version_response_reads_status_reason_and_defaults_it_to_none() -> None:
    payload = {
        "id": "version-1",
        "definition_id": "definition-1",
        "dataset_version_id": "dataset-version-1",
        "version_tag": "features-v1",
        "status": "FAILED",
    }

    assert FeatureSetVersionResponse.model_validate(payload).status_reason is None
    version = FeatureSetVersionResponse.model_validate({**payload, "status_reason": "no close column"})
    assert version.status_reason == "no close column"


def test_label_set_version_response_reads_status_reason_and_defaults_it_to_none() -> None:
    payload = {
        "id": "version-1",
        "definition_id": "definition-1",
        "feature_set_version_id": "feature-version-1",
        "version_tag": "labels_train_run",
        "status": "FAILED",
    }

    assert LabelSetVersionResponse.model_validate(payload).status_reason is None
    version = LabelSetVersionResponse.model_validate({**payload, "status_reason": "train partition: boom"})
    assert version.status_reason == "train partition: boom"


_PROMOTION: dict[str, Any] = {
    "eligible": True,
    "reason": "Rule-based strategy: trading gate passed (no predictive gate required)",
    "missing_gates": None,
    "leakage_detected": False,
}

_LIVE_ANSWER: dict[str, Any] = {
    "live_eligible": False,
    "live_reason": "strategy: trading: looser than the current defaults",
    "live_gates": [
        {
            "gate": "strategy: trading",
            "report_id": "report-1",
            "counts_for_live": False,
            "policy": "standard",
            "looser_criteria": [{"criterion": "min_sharpe", "applied": 0.1, "default": 0.5}],
            "costs": {"fill_sim_config": None, "fill_sim_source": "unknown"},
            "reason": "looser than the current defaults",
        }
    ],
}


def test_promotion_eligibility_response_reads_the_live_answer_and_defaults_it() -> None:
    older = PromotionEligibilityResponse.model_validate(_PROMOTION)
    assert (older.live_eligible, older.live_reason, older.live_gates) == (False, None, None)

    status = PromotionEligibilityResponse.model_validate({**_PROMOTION, **_LIVE_ANSWER})
    assert status.eligible is True
    assert status.model_dump() == {**_PROMOTION, **_LIVE_ANSWER}
    assert PromotionEligibilityResponse.model_validate({**_PROMOTION, "live_eligible": True}).live_eligible is True


def test_a_promotion_model_without_the_live_fields_reads_a_v1_2_0_response() -> None:
    class OlderResponse(SDKModel):
        eligible: bool
        reason: str
        missing_gates: list[str] | None = None
        leakage_detected: bool = False

    status = OlderResponse.model_validate({**_PROMOTION, **_LIVE_ANSWER})
    assert (status.eligible, status.missing_gates) == (True, None)
