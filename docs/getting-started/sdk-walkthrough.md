# Cadlag Starter SDK Demo

Apache-2.0 Starter example that walks through the public SDK surface on a Cadlag server: data ingest, dataset freeze, feature registration, model training, strategy registration, backtests, validation evidence, promotion, a paper deployment, watching its session, and stopping it. Each step prints what the server returned.

**Live run or offline preview.** Set `CADLAG_STARTER_DEMO_LIVE=1` in the environment that starts Jupyter to call a Cadlag server. Without it the notebook is an offline preview: each cell builds its request, sends nothing and prints the request. The first code cell prints which mode is on.

**Settings for a live run.**

- `CADLAG_BASE_URL`, when the API is not at `http://127.0.0.1:8000`.
- The server reads the ingest file from your workspace, the folder that `CADLAG_WORKSPACE` names or else the current folder. With the Docker runtime, run the notebook from the instance's `work/` folder or set `CADLAG_WORKSPACE` to its path.
- `CADLAG_STARTER_SYMBOL`, to trade a symbol your own broker lists.

**Demo shortcuts.** The notebook takes three shortcuts so that it runs end to end on sample data. Do not take them in your own research:

- The data is Starter's synthetic sample. A paper deployment starts only on a symbol its broker lists, so a live run stores the sample under `PHANTOM_EURUSD`, which the platform's default broker (Phantom) lists, instead of the sample's own `CADLAGDEMO`. The prices under that name are synthetic, not market data.
- The training requests switch off the check that the model beats a naive forecast (`beat_naive_forecast`), because a model trained on synthetic data need not beat it.
- The trading validation report that allows the promotion is filed by hand as `PASS`; nothing computes it from the backtest.

## Connect

```python
import os
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cadlag_sdk import CadlagClient
from cadlag_sdk.client.config import ClientConfig
from cadlag_starter.data import load_sample_ohlcv, sample_asset_path, write_sample_ohlcv
from cadlag_starter.features.sma_rsi import feature_config_payload

BASE_URL = os.getenv("CADLAG_BASE_URL", "http://127.0.0.1:8000")
LIVE_DEMO = os.getenv("CADLAG_STARTER_DEMO_LIVE") == "1"
DEMO_SUFFIX = os.getenv(
    "CADLAG_STARTER_DEMO_SUFFIX",
    time.strftime("%Y%m%d%H%M%S") if LIVE_DEMO else "demo",
)

SAMPLE_ASSET_PATH = sample_asset_path()
LIVE_SAMPLE_ASSET_PATH = Path(tempfile.gettempdir()) / f"cadlag_starter_sdk_demo_{DEMO_SUFFIX}.parquet"
if LIVE_DEMO:
    write_sample_ohlcv(LIVE_SAMPLE_ASSET_PATH, rows=720)
    sample_frame = load_sample_ohlcv(LIVE_SAMPLE_ASSET_PATH)
else:
    sample_frame = load_sample_ohlcv(SAMPLE_ASSET_PATH)

BASE_SAMPLE_SYMBOL = str(sample_frame["symbol"].iloc[0]) if "symbol" in sample_frame.columns else "CADLAGDEMO"
# A paper deployment starts only on a symbol its broker lists, and the default broker lists PHANTOM_EURUSD but not the
# sample's own symbol, so a live run trades PHANTOM_EURUSD.
DEFAULT_SYMBOL = "PHANTOM_EURUSD" if LIVE_DEMO else BASE_SAMPLE_SYMBOL
DEFAULT_INTERVAL = str(sample_frame["interval"].iloc[0]) if "interval" in sample_frame.columns else "H1"
DEFAULT_START_DATE = sample_frame["timestamp"].min().date().isoformat()
DEFAULT_END_DATE = sample_frame["timestamp"].max().date().isoformat()

SYMBOL = os.getenv("CADLAG_STARTER_SYMBOL", DEFAULT_SYMBOL)
INTERVAL = os.getenv("CADLAG_STARTER_INTERVAL", DEFAULT_INTERVAL)
START_DATE = os.getenv("CADLAG_STARTER_START_DATE", DEFAULT_START_DATE)
END_DATE = os.getenv("CADLAG_STARTER_END_DATE", DEFAULT_END_DATE)
TIMEFRAME_MINUTES_BY_INTERVAL = {
    "M1": 1,
    "M5": 5,
    "M15": 15,
    "M30": 30,
    "H1": 60,
    "H4": 240,
    "D1": 1440,
}
STRATEGY_TIMEFRAME_MINUTES = TIMEFRAME_MINUTES_BY_INTERVAL.get(INTERVAL, 1440)
SAFE_SYMBOL = "".join(char.lower() if char.isalnum() else "_" for char in SYMBOL)
SAFE_INTERVAL = "".join(char.lower() if char.isalnum() else "_" for char in INTERVAL)
DATASET_NAME = f"starter_sdk_demo_{SAFE_SYMBOL}_{SAFE_INTERVAL}"
DEMO_VERSION_TAG = f"starter-sdk-demo-{DEMO_SUFFIX}"
FEATURE_SET_NAME = f"starter_sma_rsi_{DEMO_SUFFIX}"
TENSORFLOW_MODEL_NAME = f"starter_tensorflow_basic_lstm_{DEMO_SUFFIX}"
PYTORCH_MODEL_NAME = f"starter_pytorch_basic_lstm_{DEMO_SUFFIX}"
TENSORFLOW_RUN_LABEL = f"starter-sdk-demo-tensorflow-{DEMO_SUFFIX}"
PYTORCH_RUN_LABEL = f"starter-sdk-demo-pytorch-{DEMO_SUFFIX}"
STRATEGY_NAME = f"starter_threshold_ml_demo_{DEMO_SUFFIX}"
RISK_PROFILE_NAME = f"starter_sdk_demo_risk_{DEMO_SUFFIX}"

client = CadlagClient(config=ClientConfig(base_url=BASE_URL, max_retries=0, read_timeout=300.0)) if LIVE_DEMO else None
demo_ids: dict[str, str] = {}


def _write_live_ingest_csv() -> Path:
    csv_path = Path(os.getenv("CADLAG_WORKSPACE") or Path.cwd()) / f"cadlag_starter_sdk_demo_{DEMO_SUFFIX}.csv"
    export_frame = sample_frame.copy()
    export_frame["datetime"] = export_frame["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    export_frame.loc[:, ["datetime", "open", "high", "low", "close", "volume"]].to_csv(csv_path, index=False)
    return csv_path


INGEST_FILE_PATH = _write_live_ingest_csv() if LIVE_DEMO else SAMPLE_ASSET_PATH


def _resolve_dataset_target() -> dict[str, str]:
    if client is None:
        return {"dataset_name": DATASET_NAME}
    for dataset in client.datasets.list(symbol=SYMBOL, data_type="ohlcv", limit=100):
        if dataset.interval == INTERVAL:
            return {"dataset_id": str(dataset.id)}
    return {"dataset_name": DATASET_NAME}


def _resolve_risk_profile_id() -> str:
    if client is None:
        return "risk-profile-demo"
    for profile in client.risk.list_profiles(active_only=True):
        if str(profile.name) == RISK_PROFILE_NAME:
            return str(profile.id)
    created_profile = client.risk.create_profile(name=RISK_PROFILE_NAME, metadata={"source": DEMO_VERSION_TAG})
    return str(created_profile.id)


def _wait_for_pipeline_run(run_id: str, *, timeout_seconds: float = 900.0, poll_interval: float = 1.0) -> Any:
    if client is None:
        raise RuntimeError("_wait_for_pipeline_run requires LIVE_DEMO=1")
    deadline = time.monotonic() + timeout_seconds
    latest = client.pipeline.get_run(run_id)
    while latest.status not in {"COMPLETED", "FAILED", "CANCELLED"}:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for pipeline run {run_id} to finish")
        time.sleep(poll_interval)
        latest = client.pipeline.get_run(run_id)
    if latest.status != "COMPLETED":
        detail = latest.error or f"run finished with status {latest.status}"
        raise RuntimeError(f"Pipeline run {run_id} failed: {detail}")
    return latest


def _require_pipeline_output(run: Any, key: str) -> str:
    result = run.result or {}
    output = result.get("output", {})
    value = output.get(key)
    if not isinstance(value, str) or not value:
        raise KeyError(f"Pipeline run {run.id} did not return output[{key!r}]")
    return value


def _wait_for_live_sessions(
    deployment_id: str, *, timeout_seconds: float = 60.0, poll_interval: float = 1.0
) -> list[Any]:
    if client is None:
        raise RuntimeError("_wait_for_live_sessions requires LIVE_DEMO=1")
    deadline = time.monotonic() + timeout_seconds
    sessions = client.live.list_sessions(deployment_id=deployment_id, mode="paper")
    while not sessions or all(session.status == "STARTING" for session in sessions):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for a paper session of deployment {deployment_id} to start")
        time.sleep(poll_interval)
        sessions = client.live.list_sessions(deployment_id=deployment_id, mode="paper")
    return sessions


def _show(title: str, values: Mapping[str, Any]) -> None:
    print(title)
    for key, value in values.items():
        print(f"  {key}: {value}")


def _show_offline(request: Mapping[str, Any]) -> None:
    _show("Offline preview: this request was built and not sent.", request)


def _show_training(title: str, run: Any) -> None:
    output = (run.result or {}).get("output", {})
    _show(
        title,
        {
            "status": run.status,
            "model_version_id": output.get("model_version_id"),
            "predictive_pass": output.get("predictive_pass"),
            "predictive_metrics": output.get("predictive_metrics"),
        },
    )


def _show_backtest(title: str, result: Any) -> None:
    settings = result.run_settings or {}
    fill_applied = settings.get("fill_applied")
    risk_applied = settings.get("risk_applied")
    ending_exposure = result.equity_curve[-1].get("position_value") if result.equity_curve else None
    _show(
        title,
        {
            "run_id": result.run_id,
            "fill_applied": fill_applied if fill_applied is not None else "unknown",
            "risk_applied": risk_applied if risk_applied is not None else "unknown",
            "total_pnl": result.total_pnl,
            "sharpe_ratio": result.sharpe_ratio,
            "max_drawdown": result.max_drawdown,
            "fills": len(result.fills) if result.fills is not None else "unknown",
            "ending_exposure": ending_exposure if ending_exposure is not None else "unknown",
            "total_trades": result.total_trades,
            "win_rate": result.win_rate if result.total_trades else "N/A",
        },
    )
    if fill_applied is False:
        print("Warning: This run did not apply the configured fill costs.")


if LIVE_DEMO:
    print(f"Mode: live, against {BASE_URL}.")
    print(f"Ingest file: {INGEST_FILE_PATH}")
else:
    print("Mode: offline preview. Each cell builds its request, sends nothing and prints the request.")
    print("For a live run, set CADLAG_STARTER_DEMO_LIVE=1 before you start Jupyter, and CADLAG_BASE_URL when the API")
    print("is not at http://127.0.0.1:8000; run from the instance's work/ folder or set CADLAG_WORKSPACE.")
print(f"Symbol {SYMBOL}, interval {INTERVAL}, {START_DATE} to {END_DATE}.")
```

## Ingest

```python
ingest_request = {
    "source": "csv",
    "source_id": f"cadlag-starter-sample-csv-{DEMO_SUFFIX}",
    "symbol": SYMBOL,
    "interval": INTERVAL,
    "start_date": START_DATE,
    "end_date": END_DATE,
    "file_path": str(INGEST_FILE_PATH),
}

if LIVE_DEMO:
    ingest_result = client.data.ingest(**ingest_request, **_resolve_dataset_target())
    demo_ids["dataset_id"] = str(ingest_result.dataset_id)
    _show("Ingested:", {"dataset_id": demo_ids["dataset_id"], "rows_ingested": ingest_result.rows_ingested})
else:
    demo_ids["dataset_id"] = "dataset-demo"
    _show_offline(ingest_request)
```

## Freeze

```python
freeze_request = {
    "version_tag": DEMO_VERSION_TAG,
    "start_date": START_DATE,
    "end_date": END_DATE,
    "metadata": {"source": DEMO_VERSION_TAG},
}

if LIVE_DEMO:
    dataset_version = client.datasets.freeze(demo_ids["dataset_id"], **freeze_request)
    demo_ids["dataset_version_id"] = str(dataset_version.id)
    _show("Dataset version:", {"id": demo_ids["dataset_version_id"], "version_tag": dataset_version.version_tag})
else:
    demo_ids["dataset_version_id"] = "dataset-version-demo"
    _show_offline(freeze_request)
```

## Feature Recipe

```python
feature_payload = feature_config_payload(name=FEATURE_SET_NAME, fast_window=10, slow_window=30, rsi_window=14)
feature_payload["feature_lookback"] = 29

# Feature sets hold features only; training requests supply the label set via `label=` below.

if LIVE_DEMO:
    feature_definition = client.feature_sets.register(**feature_payload)
    demo_ids["feature_set_definition_id"] = str(feature_definition.id)
    _show("Feature set definition:", {"id": demo_ids["feature_set_definition_id"], "name": FEATURE_SET_NAME})
else:
    demo_ids["feature_set_definition_id"] = "feature-definition-demo"
    _show_offline(feature_payload)
```

## Train TensorFlow

The request passes every training setting, so the server fills in none. Its `validation_config` switches off `beat_naive_forecast`, a demo shortcut. The run's output holds the validation outcome: `predictive_pass` and the `predictive_metrics` on the validation rows.

```python
tensorflow_training_payload = {
    "model_name": TENSORFLOW_MODEL_NAME,
    "framework": "tensorflow",
    "feature_set_definition_id": demo_ids["feature_set_definition_id"],
    "dataset_id": demo_ids["dataset_id"],
    "dataset_version_id": demo_ids["dataset_version_id"],
    "trainer_module_path": "cadlag_starter.trainers.tensorflow_basic",
    "label": {
        "name": "starter_demo_next_return",
        "builder": "cadlag_sdk.labels:ForwardReturn",
        "params": {"source": "close", "bars_ahead": 1, "method": "simple", "name": "next_return"},
    },
    "label_check_rows": 5,
    "symbol": SYMBOL,
    "interval": INTERVAL,
    "run_label": TENSORFLOW_RUN_LABEL,
    # Demo shortcut: no naive forecast to beat, since a model trained on synthetic data need not beat it.
    "validation_config": {"beat_naive_forecast": None},
    "hyperparameters": {
        "epochs": 3,
        "batch_size": 16,
        "learning_rate": 0.001,
        "window_size": 16,
        "device": "cpu",
        "feature_columns": ["sma_fast", "sma_slow", "rsi"],
        # The platform supplies `label_columns` and `label_schema` from `label=` above.
        "output_type": "regression",
        "output_dims": [1],
    },
}

if LIVE_DEMO:
    started_tensorflow_run = client.pipeline.start_training(**tensorflow_training_payload)
    tensorflow_run = _wait_for_pipeline_run(started_tensorflow_run.id)
    demo_ids["tensorflow_run_id"] = str(tensorflow_run.id)
    demo_ids["tensorflow_model_version_id"] = _require_pipeline_output(tensorflow_run, "model_version_id")
    demo_ids["tensorflow_feature_set_version_id"] = _require_pipeline_output(tensorflow_run, "feature_set_version_id")
    demo_ids["tensorflow_model_version_tag"] = str(
        client.models.get(demo_ids["tensorflow_model_version_id"]).version_tag
    )
    _show_training("TensorFlow training:", tensorflow_run)
else:
    demo_ids["tensorflow_run_id"] = "tensorflow-run-demo"
    demo_ids["tensorflow_model_version_id"] = "tensorflow-model-demo"
    demo_ids["tensorflow_feature_set_version_id"] = "tensorflow-feature-set-demo"
    demo_ids["tensorflow_model_version_tag"] = "tensorflow-model-tag-demo"
    _show_offline(tensorflow_training_payload)
```

## Train PyTorch

```python
pytorch_training_payload = {
    **tensorflow_training_payload,
    "model_name": PYTORCH_MODEL_NAME,
    "framework": "pytorch",
    "trainer_module_path": "cadlag_starter.trainers.pytorch_basic",
    "run_label": PYTORCH_RUN_LABEL,
}

if LIVE_DEMO:
    started_pytorch_run = client.pipeline.start_training(**pytorch_training_payload)
    pytorch_run = _wait_for_pipeline_run(started_pytorch_run.id)
    demo_ids["pytorch_run_id"] = str(pytorch_run.id)
    demo_ids["pytorch_model_version_id"] = _require_pipeline_output(pytorch_run, "model_version_id")
    demo_ids["pytorch_model_version_tag"] = str(client.models.get(demo_ids["pytorch_model_version_id"]).version_tag)
    _show_training("PyTorch training:", pytorch_run)
else:
    demo_ids["pytorch_run_id"] = "pytorch-run-demo"
    demo_ids["pytorch_model_version_id"] = "pytorch-model-demo"
    demo_ids["pytorch_model_version_tag"] = "pytorch-model-tag-demo"
    _show_offline(pytorch_training_payload)
```

## Register Strategy

```python
demo_ids["risk_profile_id"] = _resolve_risk_profile_id()

strategy_payload = {
    "strategy_name": STRATEGY_NAME,
    "version_tag": DEMO_VERSION_TAG,
    "model_versions": [demo_ids["tensorflow_model_version_tag"]],
    "symbol": SYMBOL,
    "timeframes": [STRATEGY_TIMEFRAME_MINUTES],
    "risk_profile_id": demo_ids["risk_profile_id"],
    "adapter_class": "cadlag_starter.strategies.threshold_ml.ThresholdMLStrategy",
    "selected_params": {"buy_threshold": 0.01, "sell_threshold": -0.01, "quantity": 1.0},
    "expected_output_schema": {"output_type": "regression", "expected_dims": [1]},
}

if LIVE_DEMO:
    strategy_version = client.strategies.register(**strategy_payload)
    demo_ids["strategy_version_id"] = str(strategy_version.id)
    _show("Strategy version:", {"id": demo_ids["strategy_version_id"], "status": strategy_version.status})
else:
    demo_ids["strategy_version_id"] = "strategy-version-demo"
    _show_offline(strategy_payload)
```

## Research Backtest

Both backtests use the platform portfolio and the strategy's risk profile. Set your costs once in `fill_sim_config` below. The example spells out the defaults. Check `fill_applied` and `risk_applied` in each result to see whether the run used the costs and risk checks.

`fills` counts executions. `ending_exposure` is the value still held at the final close, positive for a long position and negative for a short one. Open holdings contribute to equity and `total_pnl`. Only closed trades count toward `total_trades`, including partial closes. With no closes, `win_rate` is N/A.

```python
research_backtest_payload = {
    "mode": "research",
    "promotion_grade": False,
    "use_ml": True,
    "use_platform_portfolio": True,
    "risk_profile_id": demo_ids["risk_profile_id"],
    "fill_sim_config": {
        "spread_bps": 10.0,
        "slippage_bps": 5.0,
        "commission_per_lot": 7.0,
        "lot_size": 100_000.0,
    },
    "strategy_version_id": demo_ids["strategy_version_id"],
    "symbol": SYMBOL,
    "interval": INTERVAL,
    "start_date": f"{START_DATE}T00:00:00+00:00",
    "end_date": f"{END_DATE}T23:59:59+00:00",
    "dataset_version_id": demo_ids["dataset_version_id"],
    "feature_set_version_id": demo_ids["tensorflow_feature_set_version_id"],
    "initial_cash": 5000.0,
}

if LIVE_DEMO:
    research_backtest = client.backtest.run(**research_backtest_payload)
    demo_ids["research_backtest_id"] = str(research_backtest.run_id)
    _show_backtest("Research backtest:", research_backtest)
else:
    demo_ids["research_backtest_id"] = "research-backtest-demo"
    _show_offline(research_backtest_payload)
```

## Promotion Backtest

Reuse the research request, changing only the mode and promotion grade. The simulation makes predictions one bar at a time, so results can differ even with matching costs and risk checks.

```python
promotion_backtest_payload = {
    **research_backtest_payload,
    "mode": "simulation",
    "promotion_grade": True,
}

if LIVE_DEMO:
    promotion_backtest = client.backtest.run(**promotion_backtest_payload)
    demo_ids["promotion_backtest_id"] = str(promotion_backtest.run_id)
    _show_backtest("Promotion backtest:", promotion_backtest)
else:
    demo_ids["promotion_backtest_id"] = "promotion-backtest-demo"
    _show_offline(promotion_backtest_payload)
```

## Register Validation Report

Demo shortcut: this trading report is filed by hand as `PASS` and marked eligible for promotion; nothing computes it from the promotion backtest.

```python
validation_report_payload = {
    "report_type": "TRADING",
    "report_subtype": "STARTER_DEMO",
    "pass_fail": "PASS",
    "promotion_eligible": True,
    "model_version_id": demo_ids["tensorflow_model_version_id"],
    "strategy_version_id": demo_ids["strategy_version_id"],
    "dataset_version_id": demo_ids["dataset_version_id"],
    "backtest_run_id": demo_ids["promotion_backtest_id"],
    "metadata": {"source": DEMO_VERSION_TAG},
}

if LIVE_DEMO:
    validation_report = client.validation.register_report(**validation_report_payload)
    demo_ids["validation_report_id"] = str(validation_report.id)
    _show(
        "Trading validation report:",
        {
            "id": demo_ids["validation_report_id"],
            "pass_fail": validation_report.pass_fail,
            "promotion_eligible": validation_report.promotion_eligible,
        },
    )
else:
    demo_ids["validation_report_id"] = "validation-report-demo"
    _show_offline(validation_report_payload)
```

## Promote Strategy

```python
promotion_steps = ["TESTING", "VALIDATED", "PAPER_TRADING"]

if LIVE_DEMO:
    promotion_updates = [
        client.strategies.update_status(
            demo_ids["strategy_version_id"],
            "TESTING",
            reason="starter-sdk-demo",
        ),
        client.strategies.update_status(
            demo_ids["strategy_version_id"],
            "VALIDATED",
            reason="starter-sdk-demo",
            validated_bindings_id=demo_ids["promotion_backtest_id"],
        ),
        client.strategies.update_status(
            demo_ids["strategy_version_id"],
            "PAPER_TRADING",
            reason="starter-sdk-demo",
        ),
    ]
    promotion_steps = [update.status for update in promotion_updates]
    print(f"Strategy status after each step: {promotion_steps}")
else:
    print(f"Offline preview: the status steps {promotion_steps} were not sent.")
```

## Start a Paper Deployment

The server refuses the start when its broker does not list the strategy's symbol, and this cell then raises with the reason. The cells after it then have nothing to watch or stop, and say so.

```python
deployment_payload = {
    "strategy_version_id": demo_ids["strategy_version_id"],
    "mode": "paper",
    "initial_cash": 5000.0,
}

if LIVE_DEMO:
    deployment = client.deployments.create(**deployment_payload)
    demo_ids["deployment_id"] = str(deployment.id)
    _show(
        "Paper deployment:",
        {"id": demo_ids["deployment_id"], "status": deployment.status, "broker": deployment.broker},
    )
else:
    demo_ids["deployment_id"] = "deployment-demo"
    _show_offline(deployment_payload)
```

## Watch the Session

The paper deployment runs a session that trades on the broker's bars. Run this cell again to see its metrics change; the deployment keeps running until the last cell stops it.

```python
sessions: list[Any] = []
if "deployment_id" not in demo_ids:
    print("No paper deployment was made, so there is no session to watch.")
elif not LIVE_DEMO:
    print("Offline preview: there is no session to watch.")
else:
    sessions = _wait_for_live_sessions(demo_ids["deployment_id"])
    for session in sessions:
        _show(f"Session {session.id}:", {"status": session.status, "started_at": session.started_at})
        if session.status == "RUNNING":
            metrics = client.live.get_metrics(session.id)
            names = ("equity", "cash", "realized_pnl", "unrealized_pnl", "drawdown", "open_positions")
            _show("Session metrics:", {name: getattr(metrics, name) for name in names})
```

## Stop the Deployment

Stop the paper deployment when you have watched it. This ends the demo.

```python
stopped_deployment = None
if "deployment_id" not in demo_ids:
    print("No paper deployment was made, so there is nothing to stop.")
elif not LIVE_DEMO:
    print("Offline preview: there is nothing to stop.")
else:
    stopped_deployment = client.deployments.stop(demo_ids["deployment_id"])
    _show("Stopped deployment:", {"id": stopped_deployment.id, "status": stopped_deployment.status})
```
