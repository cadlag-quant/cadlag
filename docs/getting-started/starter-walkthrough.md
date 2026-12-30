# Starter walkthrough


This page takes you through the end-to-end workflow on sample data: from a running Cadlag instance to a host client, through the Starter notebook step by step, to a paper session that you watch and then stop. It needs no broker account and places no real order.

## Before you start

- A running Cadlag instance. The Install page, https://docs.cadlag-quant.com/1.2.0/getting-started/install/, starts one with `./cadlag up` from the release's `cadlag-docker/` directory. There, `./cadlag status` shows its state and its workspace, the `work/` directory.
- Python 3.11 or 3.12 on your machine, for the client.

## Make the host client

The client is a Python environment on your machine with the SDK, Starter and JupyterLab. It talks to the instance over its API; the server itself runs in the instance.

```bash
python3.11 -m venv ~/cadlag-client
source ~/cadlag-client/bin/activate
python -m pip install "cadlag-sdk==1.2.0" "cadlag-starter==1.2.0" jupyterlab
```

Python 3.12 works the same way.

`./cadlag up` ends by printing the address of the instance's API: `http://127.0.0.1:8000`, unless you chose another port. Set that address once, in the shell that runs the client; every later step reads it from there:

```bash
export CADLAG_BASE_URL=http://127.0.0.1:8000
```

If `./cadlag up` printed another address, export that one instead. Then check, with `python` in the same shell, that the client reaches the server and that both are the same version:

```python
import os

import cadlag_sdk
from cadlag_sdk import CadlagClient

client = CadlagClient(base_url=os.environ["CADLAG_BASE_URL"])
print(client.health()["version"], cadlag_sdk.__version__)
```

Both numbers must be `1.2.0`. If the call fails, see [Troubleshooting](../guides/troubleshooting.md).

## Copy the notebook and start Jupyter

The notebook ships inside Starter. Copy it into the instance's workspace, where the server can read the files it writes. With the default instance directory, the workspace is `~/cadlag/work`:

```bash
cd ~/cadlag/work
python -c "import importlib.resources, shutil; shutil.copy(importlib.resources.files('cadlag_starter') / 'examples' / 'sdk_demo.ipynb', 'sdk_demo.ipynb')"
```

Start Jupyter from the workspace, in the same shell, with the live flag set. Without the flag the notebook is an offline preview: each cell builds its request, sends nothing and prints the request. The notebook reads the server's address from `CADLAG_BASE_URL`.

```bash
export CADLAG_STARTER_DEMO_LIVE=1
jupyter lab
```

Open `sdk_demo.ipynb` and run its cells one at a time, from top to bottom; do not use Run All Cells. The last cell stops the paper session, so Watch the Session is the stopping point: stay there until you have seen the session trade. Each run names what it creates with the time it started, so you can run the notebook again at any time. The [SDK walkthrough](sdk-walkthrough.md) page shows the notebook's code.

### Without a browser

On a machine without a browser, run the notebook's code from a terminal instead of Jupyter: in the same shell and workspace, with both variables exported as above, run this in place of `jupyter lab`. It runs every code cell except the last, prints what each cell prints in Jupyter, and leaves a Python prompt, `>>>`, with the paper session running:

```bash
python -i -c "import json; cells = [''.join(c['source']) for c in json.load(open('sdk_demo.ipynb'))['cells'] if c['cell_type'] == 'code']; exec('\n'.join(cells[:-1]))"
```

At the prompt, watch the session again as often as you like with the first line below; when you have seen enough, stop the deployment with the second and leave Python with the third:

```python
exec(cells[-2])
exec(cells[-1])
exit()
```

## Run the notebook

Each step below is a section of the notebook. A value shown as `…` differs from run to run or between set-ups: an ID, a time, a metric, a path or the server's address.

### Connect

The first code cell connects the client and prints the mode:

```text
Mode: live, against ….
Ingest file: …/cadlag_starter_sdk_demo_….csv
Symbol PHANTOM_EURUSD, interval H1, 2025-07-01 to 2025-07-30.
```

The cell writes Starter's sample, 720 hourly bars, as a CSV file into the workspace, and the server reads it from there. The first line names the address the notebook uses, which must be the one `./cadlag up` printed. If it says `Mode: offline preview`, the live flag was not set when Jupyter started.

### Ingest

The server stores the bars under the symbol `PHANTOM_EURUSD`:

```text
Ingested:
  dataset_id: …
  rows_ingested: 720
```

### Freeze

A frozen dataset version is a fixed copy of the bars that later steps name, so that every result can be traced to the exact data it used:

```text
Dataset version:
  id: …
  version_tag: starter-sdk-demo-…
```

### Feature Recipe

The feature set names the features to compute from the bars: two simple moving averages and an RSI, from Starter's builders.

```text
Feature set definition:
  id: …
  name: starter_sma_rsi_…
```

### Train TensorFlow

The server trains a small TensorFlow model to predict the next bar's return, the label that the request names. The cell waits until the run ends:

```text
TensorFlow training:
  status: COMPLETED
  model_version_id: …
  predictive_pass: True
  predictive_metrics: {…}
```

`predictive_metrics` holds the model's scores on the rows it did not train on. By default a model must beat a naive forecast to pass. The request switches that check off, so `predictive_pass` being `True` does not mean this model beats one (see the demo shortcuts below).

### Train PyTorch

The same model and label in PyTorch, printed the same way under `PyTorch training:`. The rest of the notebook uses the TensorFlow model.

### Register Strategy

The strategy buys when the model predicts a return above a threshold and sells below another:

```text
Strategy version:
  id: …
  status: REGISTERED
```

### Research Backtest

A research backtest runs the strategy with the model over the selected period. Set the costs and risk checks here for both backtests. The promotion request copies these settings.

- Set `use_platform_portfolio=True` and pass the strategy's `risk_profile_id`. The risk checks can reduce an order's size or refuse it.
- Set `fill_sim_config` to the costs you want to model. The example uses the defaults of 10 basis points of spread, 5 basis points of slippage and a commission of 7 per 100,000 units. Adjust them to suit your market.

```text
Research backtest:
  run_id: …
  fill_applied: True
  risk_applied: True
  total_pnl: …
  sharpe_ratio: …
  max_drawdown: …
  fills: …
  ending_exposure: …
  total_trades: …
  win_rate: …
```

Check both results. If `fill_applied` is `False`, the notebook warns that the run did not apply the costs, even if the result lists them. `risk_applied` tells you whether the run used the risk checks. The notebook shows `unknown` when the result lacks the data for a field.

### Promotion Backtest

The promotion-grade simulation uses the frozen bars and prints the same fields under `Promotion backtest:`. Even with the same costs and risk checks, the numbers can differ.

- **Predictions.** Research gets predictions for the whole period at once, reusing stored predictions where available. The promotion run calls the model on each bar as it comes. A different prediction can change which orders the strategy places.
- **Fills.** In both runs, a market order decided at a bar's close uses the next available bar's open as its starting price, even across a gap. Spread and slippage raise the price for a buy and lower it for a sell. Each fill also incurs commission. A market order decided on the final backtest bar expires unfilled.

### Register Validation Report

A trading validation report records that the promotion backtest passed:

```text
Trading validation report:
  id: …
  pass_fail: PASS
  promotion_eligible: True
```

### Promote Strategy

The strategy moves through its statuses to paper trading:

```text
Strategy status after each step: ['TESTING', 'VALIDATED', 'PAPER_TRADING']
```

### Start a Paper Deployment

A paper deployment trades the strategy on a simulated account. Its broker is Phantom, the platform's built-in simulated broker, which makes synthetic bars for the symbols it lists, `PHANTOM_EURUSD` among them:

```text
Paper deployment:
  id: …
  status: RUNNING
  broker: phantom
```

If the start is refused, the cell raises with the reason, and the next two cells say that there is nothing to watch or stop. A start on a symbol the broker does not list is refused; see [Troubleshooting](../guides/troubleshooting.md).

### Watch the Session

The deployment runs a session. The cell waits until it has started and prints its state and metrics:

```text
Session …:
  status: RUNNING
  started_at: …
Session metrics:
  equity: …
  cash: …
  realized_pnl: …
  unrealized_pnl: …
  drawdown: …
  open_positions: …
```

This cell is the stopping point. The session keeps running until you stop it, and it trades only once the model's predictions cross the strategy's thresholds, so its first reading can show no orders yet. Wait a little and run the cell again to see the metrics as they are then; run the next cell only when you have seen enough.

### Stop the Deployment

The last cell stops the deployment and ends the demo:

```text
Stopped deployment:
  id: …
  status: STOPPED
```

## Read the result

- **The backtests.** `fills` counts executions. If the model's predictions stay between the strategy's thresholds, both backtests can show 0 fills and 0 PnL. Results can vary from run to run because the notebook trains a new model each time. `ending_exposure` is the value of the position at the final close, positive for a long position and negative for a short one. `total_trades` counts closed trades and `win_rate` is the share that made money. A partial close counts as a closed trade. If the strategy buys once and holds, you can see `fills: 1`, positive exposure, `total_trades: 0` and `win_rate: N/A`. The run keeps open positions in the account value at each bar's close when computing `total_pnl`, `sharpe_ratio` and `max_drawdown`.
- **Performance.** `total_pnl` is the profit or loss on the starting cash of 5,000. `sharpe_ratio` measures return per unit of risk and `max_drawdown` is the largest fall from a peak. The run leaves any remaining position open.
- **The session.** `realized_pnl` comes from closed trades and `unrealized_pnl` from open positions; at the start both are 0, and `equity` and `cash` are the 5,000 the deployment starts with.
- **The demo shortcuts.** The notebook takes three shortcuts so that it runs end to end on sample data. Do not take them in your own research:
  - The data is Starter's synthetic sample, stored under `PHANTOM_EURUSD` because a paper deployment starts only on a symbol its broker lists. The prices under that name are synthetic, not market data, so the results say nothing about a market.
  - The training requests switch off the check that the model beats a naive forecast (`beat_naive_forecast`), because a model trained on synthetic data need not beat it.
  - The trading validation report is filed by hand as `PASS`; nothing computes it from the backtest.

## Stop and keep your work

- The last cell stops the deployment. To stop the instance, run `./cadlag down` in `cadlag-docker/`; it keeps all data, and `./cadlag up` starts the instance again.
- Your notebook copy and the CSV files it writes are in `work/`. A backup of the instance does not hold `work/`, so copy it yourself. The Install page describes backup and restore.

## Next

- [Machine-learning trading development and deployment](../guides/ml-trading-development-and-deployment.md), the same workflow in detail.
- [Training labels](../guides/training-labels.md), to choose or write the label a model learns.
- [Write your own builder](../guides/write-your-own-builder.md), for features and labels from a package of your own.
- [Troubleshooting](../guides/troubleshooting.md), and [Beta status and known issues](../guides/beta-status.md).
