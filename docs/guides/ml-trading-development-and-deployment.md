# Machine-Learning Trading Development and Deployment


## 1. What Cadlag expects you to do

The end-to-end workflow is a chain of reusable artifacts:

1. Connect to the Cadlag API with `CadlagClient`.
2. Ingest or reuse OHLCV market data.
3. Freeze a reusable dataset version.
4. Register a Starter feature recipe.
5. Train one or more model artifacts through the pipeline. Each training request names its label with `label=`; [Training labels](training-labels.md) covers the label builders and the label checks.
6. Register a strategy that binds the model output to order intents.
7. Run research and promotion-grade backtests.
8. Register validation evidence from the promotion-grade result.
9. Promote the strategy through the lifecycle.
10. Create a paper deployment, watch its session and stop it.

The Starter notebook runs this chain on sample data. The [Starter walkthrough](../getting-started/starter-walkthrough.md) takes you through it step by step, with what each step prints, and the [SDK walkthrough](../getting-started/sdk-walkthrough.md) shows its code. This guide gives the same chain as one script, then the practices and the pitfalls behind it.

## 2. Before you start

- A running Cadlag instance and a host client with the SDK and Starter, at the instance's version. [Make the host client](../getting-started/starter-walkthrough.md#make-the-host-client) in the Starter walkthrough sets both up and checks them.
- Run the script from the instance's workspace, `work/` (`~/cadlag/work` for the default instance). The script writes its data file there, and the server reads it from the same path.
- The server trains the models, with the TensorFlow and PyTorch it holds. Your client sends requests and needs neither.

## 3. The end-to-end workflow as a script

The script runs on Starter's synthetic sample and needs no broker account. It names what it creates with the time it starts, so you can run it again.

```python
import tempfile
import time
from pathlib import Path

from cadlag_sdk import CadlagClient
from cadlag_sdk.client.config import ClientConfig
from cadlag_starter.data import load_sample_ohlcv, write_sample_ohlcv
from cadlag_starter.features.sma_rsi import feature_config_payload

# This example disables retries. The longer read timeout gives slow backtests more time to finish.
client = CadlagClient(config=ClientConfig(base_url="http://127.0.0.1:8000", max_retries=0, read_timeout=300.0))

# A paper deployment starts only on a symbol its broker lists. The default broker, Phantom, lists PHANTOM_EURUSD.
SYMBOL = "PHANTOM_EURUSD"
INTERVAL = "H1"
TAG = time.strftime("%Y%m%d%H%M%S")

# Demo shortcut: Starter's synthetic sample, 720 hourly bars, stored under SYMBOL. Its prices are not market data.
sample_path = Path(tempfile.gettempdir()) / f"starter_sample_{TAG}.parquet"
write_sample_ohlcv(sample_path, rows=720)
bars = load_sample_ohlcv(sample_path)
csv_path = Path.cwd() / f"starter_sample_{TAG}.csv"
bars.assign(datetime=bars["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")).loc[
    :, ["datetime", "open", "high", "low", "close", "volume"]
].to_csv(csv_path, index=False)
start_date = bars["timestamp"].min().date().isoformat()
end_date = bars["timestamp"].max().date().isoformat()


def wait_for_run(run_id: str, *, timeout_seconds: float = 900.0, poll_interval: float = 1.0):
    deadline = time.monotonic() + timeout_seconds
    run = client.pipeline.get_run(run_id)
    while run.status not in {"COMPLETED", "FAILED", "CANCELLED"}:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for pipeline run {run_id}")
        time.sleep(poll_interval)
        run = client.pipeline.get_run(run_id)
    if run.status != "COMPLETED":
        detail = run.error or f"run finished with status {run.status}"
        raise RuntimeError(f"Pipeline run {run_id} failed: {detail}")
    return run


def require_output(run, key: str) -> str:
    value = (run.result or {}).get("output", {}).get(key)
    if not isinstance(value, str) or not value:
        raise KeyError(f"Pipeline run {run.id} did not return output[{key!r}]")
    return value


# One dataset holds a symbol and interval; this is the name the Starter notebook gives it.
ingest = client.data.ingest(
    source="csv",
    source_id=f"starter-sample-{TAG}",
    symbol=SYMBOL,
    interval=INTERVAL,
    start_date=start_date,
    end_date=end_date,
    file_path=str(csv_path),
    dataset_name="starter_sdk_demo_phantom_eurusd_h1",
)

dataset_version = client.datasets.freeze(
    ingest.dataset_id, version_tag=f"starter-{TAG}", start_date=start_date, end_date=end_date
)

feature_definition = client.feature_sets.register(
    **feature_config_payload(name=f"starter_sma_rsi_{TAG}", fast_window=10, slow_window=30, rsi_window=14),
    feature_lookback=30,
)

tensorflow_run = client.pipeline.start_training(
    model_name=f"starter_tensorflow_basic_lstm_{TAG}",
    framework="tensorflow",
    feature_set_definition_id=feature_definition.id,
    dataset_id=ingest.dataset_id,
    dataset_version_id=dataset_version.id,
    trainer_module_path="cadlag_starter.trainers.tensorflow_basic",
    label={
        "name": "starter_demo_next_return",
        "builder": "cadlag_sdk.labels:ForwardReturn",
        "params": {"source": "close", "bars_ahead": 1, "method": "simple", "name": "next_return"},
    },
    label_check_rows=5,
    symbol=SYMBOL,
    interval=INTERVAL,
    run_label=f"starter-tensorflow-{TAG}",
    # Demo shortcut: a threshold that any model passes, since the sample is synthetic.
    validation_config={"min_r_squared": -1.0e12},
    hyperparameters={
        "epochs": 3,
        "batch_size": 16,
        "learning_rate": 0.001,
        "window_size": 16,
        "device": "cpu",
        "feature_columns": ["sma_fast", "sma_slow", "rsi"],
        "output_type": "regression",
        "output_dims": [1],
    },
)
tensorflow_run = wait_for_run(tensorflow_run.id)
tensorflow_model_version_id = require_output(tensorflow_run, "model_version_id")
tensorflow_feature_set_version_id = require_output(tensorflow_run, "feature_set_version_id")
tensorflow_model_version_tag = client.models.get(tensorflow_model_version_id).version_tag

risk_profile = client.risk.create_profile(name=f"starter_risk_{TAG}", metadata={"source": "ml-guide"})
strategy = client.strategies.register(
    strategy_name=f"starter_threshold_ml_{TAG}",
    version_tag=f"starter-{TAG}",
    model_versions=[tensorflow_model_version_tag],
    symbol=SYMBOL,
    timeframes=[60],
    risk_profile_id=str(risk_profile.id),
    adapter_class="cadlag_starter.strategies.threshold_ml.ThresholdMLStrategy",
    selected_params={"buy_threshold": 0.01, "sell_threshold": -0.01, "quantity": 1.0},
    expected_output_schema={"output_type": "regression", "expected_dims": [1]},
)

backtest_request = dict(
    use_ml=True,
    strategy_version_id=strategy.id,
    symbol=SYMBOL,
    interval=INTERVAL,
    start_date=f"{start_date}T00:00:00+00:00",
    end_date=f"{end_date}T23:59:59+00:00",
    dataset_version_id=dataset_version.id,
    feature_set_version_id=tensorflow_feature_set_version_id,
    initial_cash=5000.0,
)
research_backtest = client.backtest.run(mode="research", promotion_grade=False, **backtest_request)
promotion_backtest = client.backtest.run(
    mode="simulation", promotion_grade=True, use_platform_portfolio=True, **backtest_request
)

validation_report = client.validation.register_report(
    report_type="TRADING",
    report_subtype="STARTER_DEMO",
    # Demo shortcut: the report is filed by hand; nothing computes it from the backtest.
    pass_fail="PASS",
    promotion_eligible=True,
    model_version_id=tensorflow_model_version_id,
    strategy_version_id=strategy.id,
    dataset_version_id=dataset_version.id,
    backtest_run_id=promotion_backtest.run_id,
)

client.strategies.update_status(strategy.id, "TESTING", reason="ml-guide")
client.strategies.update_status(
    strategy.id, "VALIDATED", reason="ml-guide", validated_bindings_id=promotion_backtest.run_id
)
client.strategies.update_status(strategy.id, "PAPER_TRADING", reason="ml-guide")

deployment = client.deployments.create(strategy_version_id=strategy.id, mode="paper", initial_cash=5000.0)
print("deployment", deployment.id, deployment.status, deployment.broker)
deadline = time.monotonic() + 60.0
sessions = client.live.list_sessions(deployment_id=deployment.id, mode="paper")
while (not sessions or all(session.status == "STARTING" for session in sessions)) and time.monotonic() < deadline:
    time.sleep(1.0)
    sessions = client.live.list_sessions(deployment_id=deployment.id, mode="paper")
for session in sessions:
    print("session", session.id, session.status)
    if session.status == "RUNNING":
        print(client.live.get_metrics(session.id))

stopped = client.deployments.stop(deployment.id)
print("deployment", stopped.id, stopped.status)
```

The paper deployment runs on Phantom, the platform's built-in simulated broker, because the request names no broker. A start on a symbol the broker does not list is refused; [Troubleshooting](troubleshooting.md) has the message. To train the PyTorch model as well, send the same request with `framework="pytorch"`, `trainer_module_path="cadlag_starter.trainers.pytorch_basic"` and its own `model_name`.

The script takes three demo shortcuts, each marked `Demo shortcut` in its code. Do not take them in your own research:

- The data is Starter's synthetic sample, stored under `PHANTOM_EURUSD` so that a paper deployment can start. The results say nothing about a market.
- The training request lowers the validation threshold `min_r_squared`, so that a model trained on the sample passes.
- The trading validation report is filed by hand as `PASS`.

To change the parameters of a version that you have deployed, see [Live parameters](live-parameters.md). To compute features or labels with your own code, see [Write your own builder](write-your-own-builder.md).

## 4. Market data from MetaTrader 5 (optional)

Cadlag can also ingest bars, and trade, through a MetaTrader 5 terminal. It needs the Cadlag MT5 bridge and the instance's MT5 settings, which the Install page describes: https://docs.cadlag-quant.com/1.1.1/getting-started/install/. With MT5 set up, Starter's helper ingests a range of bars from it, in your client:

```bash
python -m cadlag_starter.scripts.ingest_mt5 --base-url http://127.0.0.1:8000 --symbol EURUSD --interval H1 --start-date 2026-01-05 --end-date 2026-03-31 --verify-readback
```

A symbol and interval holds bars of one provider, and an ingest of another provider's bars into it is refused. So MT5 bars go under the MT5 symbol, `EURUSD` here, and never into the `PHANTOM_EURUSD` series of the script. Phantom does not list an MT5 symbol, so a paper deployment of a strategy on one names the broker: `broker="mt5"`.

## 5. Route Cheat Sheet

| Step | SDK APIs |
|---|---|
| Connect and inspect | `CadlagClient`, health/catalog helpers |
| Ingest and read data | `data.ingest`, `data.query_ohlcv` |
| Freeze data | `datasets.freeze`, `datasets.list_versions` |
| Register features | `feature_sets.register`, `feature_sets.create_version`, `feature_sets.resolve_version` |
| Train models | `pipeline.start_training`, `pipeline.get_run`, `models.get`, `models.get_signature` |
| Register strategy | `strategies.register`, `strategies.get`, `strategies.get_bindings` |
| Backtest | `backtest.run`, `backtest.get_result`, `backtest.list_results`, `backtest.compare` |
| Validation evidence | `validation.register_report`, `validation.get_promotion_eligibility` |
| Promote | `strategies.update_status` |
| Deploy and inspect | `deployments.create`, `deployments.get`, `live.list_sessions`, `live.get_session`, `live.get_metrics` |
| Supporting operations | `risk.list_profiles`, `risk.create_profile`, `audit.query` |

## 6. Practical Recommendations

- Start with the notebook, through the [Starter walkthrough](../getting-started/starter-walkthrough.md), to confirm the client, the payloads and the connection.
- Keep feature recipes and strategies in public packages that depend on `cadlag-sdk` contracts.
- After `pipeline.start_training(...)`, poll `pipeline.get_run(...)` until the run is `COMPLETED` before reading `result["output"]`.
- Convert the returned `model_version_id` to `client.models.get(model_version_id).version_tag` before `strategies.register(...)`.
- Pass an explicit `risk_profile_id` and the training `feature_set_version_id` into ML backtests, especially promotion-grade runs.
- Use a longer `read_timeout` for long-running backtests.
- Use small epoch counts for platform plumbing checks; increase training budgets only after the route flow is healthy.
- Keep promotion-grade backtest IDs and validation report IDs. A move to `VALIDATED` names a promotion-grade run, and a move to `LIVE` needs a passing `TRADING` report for the version and a passing `PREDICTIVE` report for each model it binds.
- Use paper deployment first, then live deployment only after your broker and risk profile are configured.
- If you are using the bundled synthetic Starter sample to verify plumbing, use a permissive `validation_config` only for that demo path and keep real validation thresholds strict. With `chain_validation=True`, the chained validation judges its `PREDICTIVE` report at the same `min_accuracy` and `min_r_squared` as the training run, so a lowered threshold also gives a passing `PREDICTIVE` report that counts as promotion evidence. Its `TRADING` report is judged at the platform's default trading thresholds, which a training request cannot change, so the chained validation can still fail.
- A standalone validation request, `client.pipeline.start_validation(...)`, already accepts all seven thresholds in `validation_config` (`min_sharpe`, `max_drawdown`, `min_profit_factor`, `min_total_trades`, `min_accuracy`, `min_r_squared` and `max_overlap_bars`), while a training request overrides only the three predictive ones (`min_accuracy`, `min_r_squared` and `max_overlap_bars`). A standalone run judges its `TRADING` report with the first four; `min_accuracy` and `min_r_squared` take effect only if the request also sends `chained_predictive_metrics`, and `max_overlap_bars` has no effect there.

## 7. Common Gotchas

- **No API connection.** Check the client with the version check of [Make the host client](../getting-started/starter-walkthrough.md#make-the-host-client), and see [Troubleshooting](troubleshooting.md). The notebook, with `CADLAG_STARTER_DEMO_LIVE` unset, shows each request without sending it.
- **Training output is not ready immediately.** `start_training(...)` returns a pipeline run record, not a finished model artifact. Poll the run before reading `result["output"]`.
- **Strategy registration needs model version tags.** `strategies.register(..., model_versions=[...])` expects model artifact `version_tag` values, not model UUIDs.
- **Strategy registration needs the strategy's import path.** `adapter_class` defaults to `ThresholdStrategyAdapter`, the platform's own built-in threshold strategy, which registers without error and is not the Starter's. Give the full dotted path of the class you mean, as the notebook does with `cadlag_starter.strategies.threshold_ml.ThresholdMLStrategy`.
- **Backtests need explicit ML lineage.** ML backtests should carry the materialized `feature_set_version_id`, and promotion-grade runs require it.
- **Default risk profile may not exist.** Create or reuse an explicit active profile through `risk.list_profiles(...)` / `risk.create_profile(...)` instead of relying on hidden server seed state.
- **Training takes longer than expected.** Lower `epochs` and `window_size` while checking route wiring, then increase them when validating model quality.
- **A read timeout leaves the backtest outcome unknown.** By default, the SDK retries `POST /backtest/run` only if the request never reached the server. After a read timeout, the server may still be running the backtest. Check the results before sending the request again.
- **Feature warmup trims rows.** SMA and RSI windows need enough history before feature rows are complete.
- **Promotion to `VALIDATED` needs a promotion-grade run, and promotion to `LIVE` needs validation reports.** When you move a version to `VALIDATED` yourself, you name a promotion-grade backtest run in `validated_bindings_id`. That run must belong to the version, match its current parameters and bindings, and be of the version's symbol or of a symbol listed in the `ohlcv` entry of its `data_source_requirements` that lists that symbol; the platform does not check what the run measured. Moving a `VALIDATED` version to `PAPER_TRADING` is a manual status change that reads no validation report. Moving a version to `LIVE`, by a status change or by a live deployment, needs a passing `TRADING` report for the version and a passing `PREDICTIVE` report for each model it binds, and is refused naming the missing ones; a version that is already `LIVE` is not checked again. A paper deployment is not checked for reports.
- **Broker selection is deployment-level.** Pass `broker=...` to `deployments.create(...)` if you need an explicit paper or live broker override.
- **A paper deployment starts only on a symbol its broker lists.** The broker is the one you name, else the platform's default (Phantom, which lists only `PHANTOM_EURUSD`, `PHANTOM_AAPL` and `PHANTOM_ES`). A start, an added chain or a resume whose broker answers that it lists no bars for the strategy's symbol, or that names a broker that is neither the default nor one the platform is configured with, is refused with 422 and the `detail` names the broker. A broker that cannot answer when you start, for example because its bridge is unreachable or its terminal is not running, is not refused for it.
- **An order intent places one order and nothing more.** `OrderIntent` has no take-profit and refuses a field it does not define. Its `stop_loss` is a sizing price: the risk profile's per-trade rule reduces `quantity` by the distance to it, and no order or exit rests at it. `quantity` is in units of the instrument. A `LIMIT` order whose price a bar's range does not reach lasts one bar in a backtest and on paper; live, the broker keeps it until it fills or is cancelled, so a paper run does not show how long a live `LIMIT` order stays working.

## 8. Next

- [Training labels](training-labels.md), to choose or write the label a model learns.
- [Write your own builder](write-your-own-builder.md), for features and labels from a package of your own.
- [Live parameters](live-parameters.md), to change the parameters of a deployed version.
- [Troubleshooting](troubleshooting.md), and [Beta status and known issues](beta-status.md).
