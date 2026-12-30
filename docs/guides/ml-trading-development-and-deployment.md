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

The Starter notebook runs this chain on sample data. The [Starter walkthrough](../getting-started/starter-walkthrough.md) takes you through it step by step, with what each step prints, and the [SDK walkthrough](../getting-started/sdk-walkthrough.md) shows its code. This guide gives the same chain as one script, then predictions for another dataset version, how validation decides what may go live, and the practices and pitfalls behind it.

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
    feature_lookback=29,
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
    # Demo shortcut: no naive forecast to beat, since a model trained on synthetic data need not beat it.
    validation_config={"beat_naive_forecast": None},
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

# Two answers: eligible for VALIDATED, live_eligible for LIVE. Section 5 explains why both are False here.
promotion = client.validation.get_promotion_eligibility(strategy.id)
print("eligible", promotion.eligible, "live_eligible", promotion.live_eligible)
for gate in promotion.live_gates or []:
    print(gate["gate"], "counts for LIVE" if gate["counts_for_live"] else gate["reason"])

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
- The training request switches off the check that the model beats a naive forecast (`beat_naive_forecast`), because a model trained on synthetic data need not beat it.
- The trading validation report is filed by hand as `PASS`. It records no criteria, so it never counts for `LIVE` ([Going live: two answers](#going-live-two-answers)).

To change the parameters of a version that you have deployed, see [Live parameters](live-parameters.md). To compute features or labels with your own code, see [Write your own builder](write-your-own-builder.md).

## 4. Predictions for another dataset version

One request scores a trained model on another dataset version and stores the predictions. This example continues the script. It freezes the last ten days of the sample as a second dataset version, then scores the model on it.

```python
from datetime import timedelta

# Demo shortcut: the model was trained on these bars. In your own research, score bars it has not seen.
recent_start = (bars["timestamp"].max() - timedelta(days=9)).date().isoformat()
recent_version = client.datasets.freeze(
    ingest.dataset_id, version_tag=f"starter-recent-{TAG}", start_date=recent_start, end_date=end_date
)
window_start, window_end = f"{recent_start}T00:00:00+00:00", f"{end_date}T23:59:59+00:00"

# No feature_set_version_id: the run finds or builds the features itself.
scoring_run = client.pipeline.materialize_predictions(
    model_version_id=tensorflow_model_version_id,
    dataset_version_id=recent_version.id,
    start=window_start,
    end=window_end,
)
scoring_run = wait_for_run(scoring_run.id)
recent_feature_set_version_id = require_output(scoring_run, "feature_set_version_id")
print("features", recent_feature_set_version_id)
print("built by this run", scoring_run.result["output"]["feature_set_version_built"])

predictions = client.data.query_predictions(
    tensorflow_model_version_id,
    window_start,
    window_end,
    dataset_version_id=recent_version.id,
    feature_set_version_id=recent_feature_set_version_id,
)
print("predictions", len(predictions))
```

- **What the run does.** It uses the feature definition the model was trained with. It looks for a feature-set version of that definition that is `MATERIALIZED` and whose build record says it was built on the whole dataset version, and reuses the newest one. A version without a valid build record, such as one that an earlier release built, is skipped. When no version qualifies, the run builds a new one. It then stores the predictions under the version it reused or built.
- **What the run tells you.** Its `output` names the feature-set version it used, says whether this run built it (`feature_set_version_built`) and gives the number of predictions (`prediction_count`). The run's own `feature_set_version_id` names the version too, as soon as the run has one, and still does if the run then fails or is cancelled.
- **The window.** Send `start` and `end` with a time zone. A window that lies wholly outside the dataset version's dates is refused.
- **Naming a feature-set version.** Send `feature_set_version_id` when you want one exact version. It must have been built on the dataset version you score. One built on another dataset version is refused with 422, and the message names the fix that applies: leave the field out, or name a version built on this dataset version.
- **A model registered by hand.** The platform does not know which features it was trained with, so the request must name a feature-set version built on the dataset version. `client.feature_sets.create_version(...)` builds one.
- **Using the same features afterwards.** To validate or backtest the model on this dataset version, pass the `feature_set_version_id` the run used, with the same `dataset_version_id`, to `client.pipeline.start_validation(...)` or `client.backtest.run(...)`. A validation request is refused when its bars overlap the bars the model was trained on. The second dataset version of this example overlaps them: the model trained on the first 24 of the sample's 30 days, and the second dataset version starts on day 21. So send both `window_start` and `window_end`, for a period inside the dataset version and after the training bars, here from the start of day 25 to the end of day 30. With a dataset version that lies wholly after the training bars, you can leave the window out.
- **A build that fails.** The run ends `FAILED`, and its `error` names the feature-set version and the reason. The version keeps the reason: `client.feature_sets.resolve_version(run.feature_set_version_id).status_reason`. Fix the cause and send the request again.
- **Predictions stored by an earlier release.** An earlier release could store predictions under a feature-set version built on another dataset version. Those rows are still there, so a read that names only the model and the dataset version can return several rows for one bar. To recognise such a feature-set version, compare its `dataset_version_id`, from `client.feature_sets.resolve_version(...)`, with the dataset version you asked for. To leave its rows out, name both IDs in the read, as the example does: you then get only the rows of that feature-set version. Do not filter by the feature-set version alone, because a read served from the Parquet copy ignores that filter without the dataset version.
- **Cancelling.** `client.pipeline.cancel_run(run.id)` asks the platform to stop the run. What happens depends on what the run is doing:
    - A feature build that has started runs to its end, and no prediction starts after it. If the build succeeds, its version stays ready for reuse and the run ends `CANCELLED`. If the build fails, the version and the run both end `FAILED`, with the build's reason.
    - A prediction that is running is stopped at once. The run ends `CANCELLED`, and predictions it already stored stay stored.
    - If the predictions were already finished when the cancel arrived, the run still ends `COMPLETED`.

## 5. Validation and going live

A strategy version needs a passing `TRADING` report, and a passing `PREDICTIVE` report for each model it binds. The platform writes them when you train with `chain_validation=True` (both reports) or send a validation request (the `TRADING` report). This section shows how the platform judges them, and what a version needs before it trades real money.

### Set the criteria

You name the criteria in `validation_config`, on a training or a validation request. The platform applies the keys you send over its own defaults. Send `None` to switch a criterion off.

| Report | Criteria |
|---|---|
| `TRADING` | `min_sharpe`, `max_drawdown`, `min_profit_factor`, `min_total_trades`, `min_win_rate`, `min_total_return` |
| `PREDICTIVE`, a class label | `min_accuracy`, `min_f1`, `min_precision`, `min_recall`, `beat_majority_class`, `max_accuracy`, `max_overlap_bars` |
| `PREDICTIVE`, a float label | `min_r_squared`, `max_mae`, `max_rmse`, `beat_naive_forecast`, `max_r_squared`, `max_overlap_bars` |

- **You may send any of these keys on either request.** Each report applies only its own. On a training request, the predictive criteria judge the model at the end of training, and the chained validation judges its reports with the same request keys.
- **The defaults come from the server.** They are in `pipeline.validation_defaults` of its `platform.yaml`, which [Upgrade from an earlier release](#upgrade-from-an-earlier-release) shows whole. The server reads the file when it starts, so an operator who edits it restarts the server.
- **Each report records the criteria it applied**, defaults included, in its `gate_details`, with `None` for one that was off.
- **A minimum or maximum passes when it is met exactly.** `max_drawdown` is a size: 0.25 allows a fall of 25 %. The two `beat_…` switches need a strict win. A criterion that is on fails when its metric was not measured.

### Validate on bars the model has not seen, at your own costs

This example continues the script. It validates the strategy on the end of the sample, after the bars the model was trained on, at costs you choose.

```python
import json
from datetime import datetime, timedelta

# The last bar the model was trained on, which the training run recorded.
model_config = client.models.get_config(tensorflow_model_version_id).config_json
training_end = datetime.fromisoformat(model_config["training_range_end"])

# The training run also built features for the bars after its training range. Their first 29 bars are warmup and
# have no feature row (feature_lookback=29), so the window starts after them.
unseen_feature_set_version_id = require_output(tensorflow_run, "val_feature_set_version_id")
unseen_start = training_end + timedelta(hours=1 + 29)

validation_run = client.pipeline.start_validation(
    model_version_id=tensorflow_model_version_id,
    strategy_version_id=strategy.id,
    dataset_version_id=dataset_version.id,
    feature_set_version_id=unseen_feature_set_version_id,
    window_start=unseen_start.isoformat(),
    window_end=f"{end_date}T23:59:59+00:00",
    fill_sim_config={"spread_bps": 2.0, "slippage_bps": 1.0, "commission_per_lot": 5.0, "lot_size": 100000.0},
    # Your keys apply over the defaults. A min_total_trades of your own applies under either policy.
    validation_config={"max_drawdown": 0.2, "min_win_rate": 0.4, "min_total_trades": 30},
)
validation_run = wait_for_run(validation_run.id)
for warning in validation_run.warnings:
    print("warning", warning)
```

- **The window.** You send both bounds, each with a time zone, inside the dataset version's dates. The platform replays the bars of that window only. Leave both out to validate the whole dataset version.
- **The features.** The platform needs a feature row for every bar of the window. `feature_set_version_id` in the training output covers the training split only, so the example names `val_feature_set_version_id`, which covers the bars after it.
- **The training range.** You choose a window that overlaps the bars the model was trained on, and the platform refuses the request with 422, naming both ranges. When it does not know the whole training range, as for a model registered by hand, it runs the validation and warns: `Training range unknown for model …: the window was not checked against the bars it trained on`.
- **The costs.** The platform uses the `fill_sim_config` you send, else the one of the risk profile, else its own default. The report records the costs and where they came from (`costs`), and the window (`window`).

A run that ends `COMPLETED` has judged the strategy; the report's `pass_fail` says how. On the synthetic sample expect `FAIL`.

### The two policies, `standard` and `holding`

A strategy that buys and holds closes few trades, so a minimum trade count would always fail it. The platform therefore has two sets of trading defaults. You do not choose one; the platform picks it from the finished backtest. It applies `holding` when both of these are true, and `standard` otherwise:

1. the run ends with an open position; and
2. it closed fewer trades than the `min_total_trades` default of `standard`, whatever your request sets.

As shipped, `holding` switches off `min_total_trades` and `min_profit_factor` and keeps the rest. An open position too small to be anything but a rounding leftover of the run's own sizes counts as flat.

The run and its `TRADING` report both record the policy and the numbers behind it:

```python
stages = {stage["stage_name"]: stage for stage in validation_run.stages}
judged = stages["generate_reports"]["output_json"]
if isinstance(judged, str):  # A stage's output can arrive as JSON text.
    judged = json.loads(judged)
print("policy", judged["policy"], judged["policy_switch"])

trading_report = client.validation.list_reports(report_type="TRADING", strategy_version_id=strategy.id, limit=1)[0]
trading_details = trading_report.gate_details or {}
print("trading report", trading_report.pass_fail, trading_details.get("policy"), trading_details.get("costs"))
```

- **To keep a trade count under `holding`, send `min_total_trades` yourself**, as the example does. A key you send applies under either policy. The same holds for `min_profit_factor`.
- **Know the limit of this rule.** It does not look at how long a position was held. A strategy that closes some trades, but fewer than the default, and leaves one position open at the end switches to `holding`, and its trade count and profit factor are then not judged unless you set them.

### The gap between the training and the validation bars

Set `purge_gap_bars` on a training request to leave that many bars between the training and the validation split, in neither of them. The default is 0. With `dataset_split_mode="date_range"`, the platform checks that at least that many bars lie between `train_end` and `val_start`.

You do not need the gap to keep features and labels apart. The platform builds them for each split on its own, so no feature or label reads across the boundary, whatever the gap. The gap only separates bars that resemble each other because they are close in time.

### What your trainer sees, and what the gate judges

- **Your trainer's `val_data`** is a slice cut from the end of the training split, not the validation split. `trainer_val_fraction` sets its size; the default is 0.1. The platform passes it to your trainer for every epoch, so you can use it for early stopping.
- **The gate judges the validation split**, which your trainer never receives.

### The baselines, and how to read a `PREDICTIVE` report

The platform scores a simple baseline on the same bars as your model, and by default your model must beat it.

- **Class label** (`beat_majority_class`): the baseline always predicts the most common class of the training split. Your model's accuracy must be higher.
- **Float label** (`beat_naive_forecast`): the baseline predicts no change. That is zero for the `ForwardReturn` and `ForwardChange` labels, the bar's own value for `ForwardValue`, and the training mean for any other builder. Your model's RMSE must be lower.

```python
for report in client.validation.list_reports(report_type="PREDICTIVE", model_version_id=tensorflow_model_version_id):
    details = report.gate_details or {}
    print("predictive report", report.pass_fail, details.get("output_type"), details.get("measured"))
```

`output_type` says which criteria applied. `measured` holds the values the verdict used beside the report's own metric columns: the baseline (`naive_forecast_rmse`, or `majority_class_accuracy`), the overlap with the training bars (`overlap_bars`) and `leakage_detected`. A model with several outputs has one entry for each under `per_output`, and each must pass. `max_accuracy` and `max_r_squared` are suspicion limits: a score above them fails, because a score that good usually means that the model saw the answer.

The script's model has no `PREDICTIVE` report, because its training run does not set `chain_validation`, so this prints nothing.

### Going live: two answers

`client.validation.get_promotion_eligibility(...)` gives two answers, and the script prints both.

- **`eligible`** is the answer for `VALIDATED`: every gate has a passing report, and no report of the gate has a leakage finding. The gates are `strategy: trading`, and `<model tag>: predictive` for each bound model.
- **`live_eligible`** is the answer for `LIVE`. It also needs, for every gate, a pass that counts for `LIVE`: one judged by criteria no looser than the server's current defaults.

So you can loosen a criterion for research and still reach `PAPER_TRADING`, but that pass does not open `LIVE`. `live_reason` names each gate that does not count, and `live_gates` has one entry for each gate:

- `report_id`, the report the entry is about, and `counts_for_live`;
- `looser_criteria`, each with the value applied and the current default. A lower minimum, a higher maximum and a criterion switched off are looser. A criterion whose default is off sets no limit;
- `policy`, whose defaults the trading report is compared with, and `costs`, the costs of its run. Costs are shown so that you can judge them; they never decide whether a pass counts;
- `reason`, when the gate does not count.

Three things follow:

- **A pass that records no criteria never counts for `LIVE`**, though it makes `eligible` true. A report filed by hand usually records none.
- **The answer is worked out each time you ask**, with the defaults the server holds then. When an operator tightens a default, an old pass can stop counting.
- **An older pass that counts still counts** behind a newer, looser one. A leakage finding on any report of a gate blocks it.

In the script both answers are `False`, for two reasons. The model has no `PREDICTIVE` pass, and the hand-filed `TRADING` pass records no criteria. The script's moves still succeed: the move to `VALIDATED` checks the backtest run it names, and the move to `PAPER_TRADING` reads no report.

**Moving to `LIVE`.** You move a version to `LIVE` by a status change, or by a live start or an added live chain, and the platform refuses it while `live_eligible` is `False`. It then names each gate and why. A resume, and the recovery after a server restart, are refused in the same way when the version is not `LIVE`, for example after you moved it back to `PAPER_TRADING` while its session kept running. A version that is already `LIVE` is not checked again.

**What the platform does not check.** A report you file over HTTP or Python, and `chained_predictive_metrics` you send with a validation request, are stored as you wrote them. They count by the same rules, `LIVE` included, although nothing computed them. The [agent tools](agents-cli-and-mcp.md) file no report and refuse the `chained_…` keys. A report's own `promotion_eligible` field is not the `LIVE` answer.

### Refusals and their messages

A `…` stands for a value. A request refused with 422 or 409 changes nothing.

| When | You get | Message |
|---|---|---|
| A `validation_config` key that is not a criterion, `extras` included | 422 | names the key |
| A value outside a criterion's range, text for a number, or `30.0` for a count | 422 | `… must be a number from 0 to 1, or null, got …`, with the range of that criterion |
| One window bound without the other | 422 | `window_start: required with window_end; send both bounds or neither` |
| A bound without a time zone | 422 | `window_start: must be a date and time with a time zone, got …` |
| A start after the end | 422 | `window_start: … is after window_end …` |
| A window outside the dataset version | 422 | `window_start, window_end: the window … is not inside the dates of the dataset version, …` |
| A window over the training range | 422 | `model_version_id: model … trained on …, and the window … overlaps it from …. Choose a window that starts after the training range` |
| A window with no stored bar | the run ends `FAILED` | `The window … holds no stored bar of dataset version …` |
| A bar of the window with no feature row | the run ends `FAILED` | `snapshot feature coverage mismatch: missing=…`, with the first and last bar missing |
| A negative or fractional gap | 422 | `purge_gap_bars must be an integer of at least 0, got …` |
| A gap that leaves no validation bars | the run ends `FAILED` | `Val partition is empty after split (…)` |
| A gap wider than the dates leave | the run ends `FAILED` | `date_range mode requires val_start after train_end with at least … stored bars between them …` |
| A trainer slice of 0 or less, or 1 or more | 422 | `trainer_val_fraction must be a number above 0 and below 1, got …` |
| A slice, or the training bars before it, too short for one sample | the run ends `FAILED` | `The … of the training split holds no sample window: …` |
| A status change to `LIVE` while `live_eligible` is `False` | 409 | `Cannot transition to LIVE: promotion to LIVE is refused: <gate>: <reason> (report …)…` |
| A live start, an added live chain or a resume that would make that move | 422 | `live deployment refused: promotion to LIVE is refused: <gate>: <reason> (report …)…` |
| A recovery that would make that move | the deployment ends in `ERROR` | the same text, in the server's log and alert |
| A missing or wrong default in `platform.yaml` | the server does not start | names the key under `pipeline.validation_defaults` |

The reasons are `no PASS`, `records no criteria`, `looser than the current defaults` (then each criterion with its value and the default), `invalid value for …`, `unknown policy …`, `unknown output_type …` and `data leakage detected`. For example:

```text
promotion to LIVE is refused: strategy: trading: looser than the current defaults (report 0193…): min_sharpe=0.1 (default 0.5); my-model-v1: predictive: no PASS
```

### Upgrade from an earlier release

These steps are for an instance whose `configs/platform.yaml` does not hold the whole [defaults block](#the-defaults-block-for-step-1). The old bundle is the one the instance runs on now, and the new bundle is the one you upgrade to. After this upgrade, a pass at loosened criteria no longer counts for `LIVE`. A version that is `LIVE` is not affected. A version that you moved back from `LIVE` while its live session kept running is: the first recovery on the new bundle checks it, and refuses it when its passes do not count. Follow these steps in order, so that you see the answer before any session is recovered.

**Before you start,** know what the steps cost. From step 2 to step 6 no session trades, and open positions and working orders stay at the broker with nothing tending them. Do this while the market is closed, or close the positions first.

1. If you carry your own `configs/platform.yaml` over to the new bundle, add the whole [defaults block](#the-defaults-block-for-step-1) to it. Without the block, the new bundle's server does not start. The new bundle's own file has it already.
2. From the old bundle, run `./cadlag restart --safe`. The server restarts in safe start, and the instance remembers it. The new bundle's `restart` would be refused, because `restart` does not upgrade.
3. Still from the old bundle, run `./cadlag down`, then `./cadlag backup --force`. In safe start your deployments stay `RUNNING`, and a backup refuses `RUNNING` deployments without `--force`.
4. From the new bundle, run `./cadlag up`. The instance is still in safe start: the server connects no broker, recovers no session, and refuses only changes to deployments and sessions.
5. Run [the check](#the-check-for-step-5). It prints the answer for each version that a recovery would load and that is not `LIVE`. For a version that prints `False`, validate it again so that it has a pass that counts, or accept that recovery refuses it.
6. Run `./cadlag up --allow-live`. The server leaves safe start and recovers your sessions. Do not run a plain `./cadlag restart` before this step: it leaves safe start too, and recovery runs at once.

A recovery that refuses one version sets its whole deployment to `ERROR`, with every chain in it. So in a deployment of several chains, one version that does not count also stops the chains whose versions do. To fix it, register a pass that counts and start the deployment again.

#### The defaults block for step 1

```yaml
pipeline:
  validation_defaults:
    predictive:
      beat_majority_class: true
      beat_naive_forecast: true
      min_accuracy: null
      min_f1: null
      min_precision: null
      min_recall: null
      min_r_squared: null
      max_mae: null
      max_rmse: null
      max_accuracy: 0.95
      max_r_squared: 0.99
      max_overlap_bars: 0
    standard:
      min_sharpe: 0.5
      max_drawdown: 0.25
      min_profit_factor: 1.1
      min_total_trades: 30
      min_win_rate: null
      min_total_return: null
    holding:
      min_sharpe: 0.5
      max_drawdown: 0.25
      min_profit_factor: null
      min_total_trades: null
      min_win_rate: null
      min_total_return: null
```

#### The check for step 5

Run it from your client, with `client` as in the script:

```python
to_check = set()
offset = 0
while page := client.live.list_sessions(mode="live", limit=100, offset=offset):
    # Recovery loads these sessions only; a STOPPED or ERROR session stays as it is.
    to_check.update(str(row.strategy_version_id) for row in page if row.status in {"STARTING", "RUNNING", "PAUSED"})
    offset += len(page)
for version_id in sorted(to_check):
    version = client.strategies.get(version_id)
    if version.status != "LIVE":
        answer = client.validation.get_promotion_eligibility(version_id)
        print(version_id, version.status, "live_eligible", answer.live_eligible, answer.live_reason)
```

## 6. Market data from MetaTrader 5 (optional)

Cadlag can also ingest bars, and trade, through a MetaTrader 5 terminal. It needs the Cadlag MT5 bridge and the instance's MT5 settings, which the Install page describes: https://docs.cadlag-quant.com/1.2.0/getting-started/install/. With MT5 set up, Starter's helper ingests a range of bars from it, in your client:

```bash
python -m cadlag_starter.scripts.ingest_mt5 --base-url http://127.0.0.1:8000 --symbol EURUSD --interval H1 --start-date 2026-01-05 --end-date 2026-03-31 --verify-readback
```

A symbol and interval holds bars of one provider, and an ingest of another provider's bars into it is refused. So MT5 bars go under the MT5 symbol, `EURUSD` here, and never into the `PHANTOM_EURUSD` series of the script. Phantom does not list an MT5 symbol, so a paper deployment of a strategy on one names the broker: `broker="mt5"`.

## 7. Route Cheat Sheet

| Step | SDK APIs |
|---|---|
| Connect and inspect | `CadlagClient`, health/catalog helpers |
| Ingest and read data | `data.ingest`, `data.query_ohlcv` |
| Freeze data | `datasets.freeze`, `datasets.list_versions` |
| Register features | `feature_sets.register`, `feature_sets.create_version`, `feature_sets.resolve_version` |
| Train models | `pipeline.start_training`, `pipeline.get_run`, `models.get`, `models.get_config`, `models.get_signature` |
| Store and read predictions | `pipeline.materialize_predictions`, `data.query_predictions` |
| Register strategy | `strategies.register`, `strategies.get`, `strategies.get_bindings` |
| Backtest | `backtest.run`, `backtest.get_result`, `backtest.list_results`, `backtest.compare` |
| Validation evidence | `pipeline.start_validation`, `validation.list_reports`, `validation.register_report`, `validation.get_promotion_eligibility` |
| Promote | `strategies.update_status` |
| Deploy and inspect | `deployments.create`, `deployments.get`, `live.list_sessions`, `live.get_session`, `live.get_metrics` |
| Supporting operations | `risk.list_profiles`, `risk.create_profile`, `audit.query` |

## 8. Practical Recommendations

- Start with the notebook, through the [Starter walkthrough](../getting-started/starter-walkthrough.md), to confirm the client, the payloads and the connection.
- Keep feature recipes and strategies in public packages that depend on `cadlag-sdk` contracts.
- After `pipeline.start_training(...)`, poll `pipeline.get_run(...)` until the run is `COMPLETED` before reading `result["output"]`.
- Convert the returned `model_version_id` to `client.models.get(model_version_id).version_tag` before `strategies.register(...)`.
- Pass an explicit `risk_profile_id` and the training `feature_set_version_id` into ML backtests, especially promotion-grade runs.
- Use a longer `read_timeout` for long-running backtests.
- Use small epoch counts for platform plumbing checks; increase training budgets only after the route flow is healthy.
- Keep promotion-grade backtest IDs and validation report IDs. A move to `VALIDATED` names a promotion-grade run. A move to `LIVE` needs, for the version's `TRADING` gate and for the `PREDICTIVE` gate of each model it binds, a pass judged by criteria no looser than the server's defaults. Read `live_eligible` before you plan a live start.
- Use paper deployment first, then live deployment only after your broker and risk profile are configured.
- If you use the bundled synthetic Starter sample to check the plumbing, loosen `validation_config` for that demo path only. A pass at loosened criteria still makes the version `eligible` for `VALIDATED`, but it does not count for `LIVE`.
- Take `PREDICTIVE` evidence from a training run with `chain_validation=True`. A standalone validation request writes the `TRADING` report only, unless you send `chained_predictive_metrics` with it. The platform then judges and stores your numbers as you sent them, without computing them, so do not use that key to make evidence.
- Any request may set any criterion of either report. [Set the criteria](#set-the-criteria) lists them.

## 9. Common Gotchas

- **No API connection.** Check the client with the version check of [Make the host client](../getting-started/starter-walkthrough.md#make-the-host-client), and see [Troubleshooting](troubleshooting.md). The notebook, with `CADLAG_STARTER_DEMO_LIVE` unset, shows each request without sending it.
- **Training output is not ready immediately.** `start_training(...)` returns a pipeline run record, not a finished model artifact. Poll the run before reading `result["output"]`.
- **Strategy registration needs model version tags.** `strategies.register(..., model_versions=[...])` expects model artifact `version_tag` values, not model UUIDs.
- **Strategy registration needs the strategy's import path.** `adapter_class` defaults to `ThresholdStrategyAdapter`, the platform's own built-in threshold strategy, which registers without error and is not the Starter's. Give the full dotted path of the class you mean, as the notebook does with `cadlag_starter.strategies.threshold_ml.ThresholdMLStrategy`.
- **Backtests need explicit ML lineage.** ML backtests should carry the materialized `feature_set_version_id`, and promotion-grade runs require it.
- **Default risk profile may not exist.** Create or reuse an explicit active profile through `risk.list_profiles(...)` / `risk.create_profile(...)` instead of relying on hidden server seed state.
- **Training takes longer than expected.** Lower `epochs` and `window_size` while checking route wiring, then increase them when validating model quality.
- **A read timeout leaves the backtest outcome unknown.** By default, the SDK retries `POST /backtest/run` only if the request never reached the server. After a read timeout, the server may still be running the backtest. Check the results before sending the request again.
- **Feature warmup trims rows.** SMA and RSI windows need enough history before feature rows are complete.
- **Promotion to `VALIDATED` needs a promotion-grade run, and promotion to `LIVE` needs validation reports.** When you move a version to `VALIDATED` yourself, you name a promotion-grade backtest run in `validated_bindings_id`. That run must belong to the version, match its current parameters and bindings, and be of the version's symbol or of a symbol listed in the `ohlcv` entry of its `data_source_requirements` that lists that symbol; the platform does not check what the run measured. Moving a `VALIDATED` version to `PAPER_TRADING` is a manual status change that reads no validation report. Moving a version to `LIVE`, by a status change or by a live deployment, needs a pass that counts for `LIVE` on every gate, and is refused naming each gate that has none and why ([Going live: two answers](#going-live-two-answers)); a version that is already `LIVE` is not checked again. A paper deployment is not checked for reports.
- **Broker selection is deployment-level.** Pass `broker=...` to `deployments.create(...)` if you need an explicit paper or live broker override.
- **A paper deployment starts only on a symbol its broker lists.** The broker is the one you name, else the platform's default (Phantom, which lists only `PHANTOM_EURUSD`, `PHANTOM_AAPL` and `PHANTOM_ES`). A start, an added chain or a resume whose broker answers that it lists no bars for the strategy's symbol, or that names a broker that is neither the default nor one the platform is configured with, is refused with 422 and the `detail` names the broker. A broker that cannot answer when you start, for example because its bridge is unreachable or its terminal is not running, is not refused for it.
- **An order intent places one order and nothing more.** `OrderIntent` has no take-profit and refuses a field it does not define. Its `stop_loss` is a sizing price: the risk profile's per-trade rule reduces `quantity` by the distance to it, and no order or exit rests at it. `quantity` is in units of the instrument. A `LIMIT` order whose price a bar's range does not reach lasts one bar in a backtest and on paper; live, the broker keeps it until it fills or is cancelled, so a paper run does not show how long a live `LIMIT` order stays working.

## 10. Next

- [Training labels](training-labels.md), to choose or write the label a model learns.
- [Write your own builder](write-your-own-builder.md), for features and labels from a package of your own.
- [Live parameters](live-parameters.md), to change the parameters of a deployed version.
- [Troubleshooting](troubleshooting.md), and [Beta status and known issues](beta-status.md).
