# Cadlag for AI agents

This file tells AI coding agents how to install, use and test Cadlag, and the
rules to follow when they drive it. People are welcome to read it too. The
[README](README.md) is the general introduction. Cadlag 1.2.0 is a public beta.

## Safety rules

Cadlag can trade with real money through a connected broker. Follow these
rules whatever the task:

1. **Use paper mode.** Create every deployment with `"mode": "paper"`. Paper
   mode simulates fills and sends no order to a broker.
2. **Never start live trading without an explicit instruction.** Live mode
   sends real orders. Only a direct instruction from the user, for this
   deployment, allows any of these: creating a deployment with
   `"mode": "live"`, adding a chain to a live deployment, moving a strategy
   to `LIVE`, resuming a paused live session, or triggering a restart that
   resumes live trading. If you are unsure, ask and use paper mode meanwhile.
3. **Always pass `mode`.** The API requires it: a deployment request without
   `mode` is rejected with HTTP 422, and no mode is ever assumed. Write it
   explicitly even where your code has a default.

```python
from cadlag_sdk import CadlagClient

with CadlagClient(base_url="http://localhost:8000") as client:
    deployment = client.deployments.create(
        strategy_version_id="<strategy version id>",
        mode="paper",
        initial_cash=5000.0,
    )
    client.deployments.stop(str(deployment.id))
```

## Install

Cadlag runs as a local Docker instance on x86-64 Linux, WSL2 included. Get the
release at its tag and start the instance; the requirements and every launcher
command are in [`cadlag-docker/README.md`](cadlag-docker/README.md):

```bash
git clone --branch v1.2.0 https://github.com/cadlag-quant/cadlag.git cadlag-1.2.0
cd cadlag-1.2.0/cadlag-docker
./cadlag up
```

`./cadlag up` prints the API's URL, by default `http://127.0.0.1:8000` (another
port through `CADLAG_PORT`); `./cadlag down` stops the instance and keeps its
data in Docker volumes until `./cadlag destroy`. A bare `cadlag` on your `PATH`
is the SDK's command, not this launcher.

Drive the instance from a host client on Python 3.11 or 3.12 (Starter's
TensorFlow extra installs on Python 3.11 only):

```bash
python -m pip install "cadlag-sdk==1.2.0" "cadlag-starter==1.2.0"
```

From a clone of this repository, all four packages install from source instead:

```bash
python -m pip install ./cadlag-sdk ./cadlag-ce ./cadlag-starter ./cadlag-quant
```

A pip install gives the packages and the client, not a running server; the
server is the Docker instance above.

## The end-to-end workflow

The Starter notebook, `cadlag_starter/examples/sdk_demo.ipynb`, runs these steps
on sample data. Copy it into the instance's `work/` directory, set
`CADLAG_STARTER_DEMO_LIVE=1` (and `CADLAG_BASE_URL` for another port) and run it
from there; without the flag it builds the requests and calls nothing. Each step
below names its call on a `CadlagClient`, what it takes and what it returns. Stop
at the first step that raises and see Recovery.

1. **Ingest.** `client.data.ingest(source="csv", source_id=..., file_path=...,
   symbol=..., interval=..., start_date=..., end_date=..., dataset_name=...)`.
   With the Docker instance the file must be under its `work/` directory. Use
   the symbol you will trade: a paper start runs only on a symbol its broker
   lists, and the default broker lists `PHANTOM_EURUSD`, which the notebook
   uses. Returns the rows written and the `dataset_id`.
2. **Freeze.** `client.datasets.freeze(dataset_id, version_tag=...,
   start_date=..., end_date=...)`. Returns the dataset version; keep its `id`.
3. **Feature set.** `client.feature_sets.register(**payload)`, where `payload`
   is Starter's `cadlag_starter.features.sma_rsi.feature_config_payload(name=...)`
   with `feature_lookback` set to the rows its warmup trims, the longest window
   less one (29 by default). Returns the feature set definition; keep its `id`.
4. **Train.** `client.pipeline.start_training(model_name=..., framework=...,
   trainer_module_path=..., dataset_id=..., dataset_version_id=...,
   feature_set_definition_id=..., label={"name": ..., "builder": ...,
   "params": {...}}, symbol=..., interval=..., hyperparameters={...})`, for
   example `framework="pytorch"` with
   `trainer_module_path="cadlag_starter.trainers.pytorch_basic"`. The
   notebook's `hyperparameters` name the trainer's `feature_columns`,
   `output_type` and `output_dims`, and its `validation_config` switches
   off `beat_naive_forecast`, a demo shortcut for sample data. Returns a run;
   poll `client.pipeline.get_run(run_id)` until its `status` is `COMPLETED`,
   `FAILED` or `CANCELLED`. A completed run's `result["output"]` holds
   `model_version_id` and `feature_set_version_id`.
5. **Strategy.** `client.strategies.register(strategy_name=..., version_tag=...,
   model_versions=[...], symbol=..., timeframes=[...], risk_profile_id=...,
   adapter_class=..., selected_params={...})`, with a risk profile from
   `client.risk.create_profile(name=...)`. `model_versions` takes each model's
   version tag, read with `client.models.get(model_version_id).version_tag`.
   The notebook's `adapter_class` is
   `"cadlag_starter.strategies.threshold_ml.ThresholdMLStrategy"`. Returns the
   strategy version; keep its `id`.
6. **Backtest.** `client.backtest.run(mode=..., promotion_grade=...,
   strategy_version_id=..., dataset_version_id=..., feature_set_version_id=...,
   symbol=..., interval=..., start_date=..., end_date=..., initial_cash=...)`.
   The promotion-grade run that step 7 uses takes `mode="simulation"`,
   `promotion_grade=True` and `use_platform_portfolio=True`, and checks the
   bound files before it starts. Returns the result with `run_id`,
   `total_pnl`, `sharpe_ratio`, `max_drawdown`, `win_rate` and `total_trades`.
7. **Validate and promote.** `client.validation.register_report(report_type="TRADING",
   pass_fail="PASS", promotion_eligible=True, model_version_id=...,
   strategy_version_id=..., dataset_version_id=..., backtest_run_id=...)`
   with the promotion-grade backtest's `run_id`; the notebook files this
   report by hand, a demo shortcut. Then
   `client.strategies.update_status(strategy_version_id, STATUS, reason=...)`
   through `TESTING`, `VALIDATED` (with `validated_bindings_id` set to that
   `run_id`) and `PAPER_TRADING`. Each call returns the strategy version with
   its new `status`.
8. **Paper deployment.** `client.deployments.create(strategy_version_id=...,
   mode="paper", initial_cash=...)`. Returns the deployment; keep its `id`.
9. **Watch.** `client.live.list_sessions(deployment_id=..., mode="paper")`
   returns the deployment's sessions; `client.live.get_metrics(session_id)`
   returns a session's metrics. The notebook's watch cell prints both and can
   be run again while the deployment runs.
10. **Stop.** `client.deployments.stop(deployment_id)` closes out each session
    and stops the deployment; the notebook does this in its last cell. When the
    paper deployment was refused, the watch and stop cells only say that there
    is nothing to watch or stop. This is the end of the workflow. `./cadlag down`
    then stops the instance.

## Research commands and the MCP server

The `cadlag` command runs the research steps without a script, and `cadlag mcp`
offers the same commands to an agent as MCP tools. Install the SDK with its
`mcp` extra on the user's machine, beside the agent:

```bash
python -m pip install "cadlag-sdk[mcp]==1.2.0"
```

- **Start.** The agent's client starts `cadlag mcp` and talks to it over standard
  input and output: the command is `cadlag`, its arguments are `mcp` and, for
  another address than `http://localhost:8000`, `--url` with the address.
  `CADLAG_BASE_URL` sets the address too.
- **Results.** With `--json` a command writes one JSON object: `ok`, `command`,
  `data` or `error`, and `warnings`. A tool returns the same object. Tools never
  wait for a run: read it with `get`, kind `pipeline-run`, until it ends.
- **Paper only.** The commands and tools act on paper deployments and paper
  sessions. The MCP server offers no live tools. The safety rules above hold for
  everything else you do.
- **Evidence.** A model's `PREDICTIVE` evidence comes from a training run with
  `chain_validation` true. No command files a validation report, and a body with
  a key that starts with `chained_` is refused.
- **Look-ahead.** `cadlag conform` is an optional check of a feature or label
  builder on the user's machine. It samples rows, so it can find look-ahead but
  cannot prove that there is none.

`cadlag --help` lists the commands. The guide has the tools, errors and a whole
research loop: https://docs.cadlag-quant.com/1.2.0/guides/agents-cli-and-mcp/.

## Recovery

A refused request raises a `CadlagError` subclass from
`cadlag_sdk.client.exceptions` whose message names the cause and, where there
is one, the fix. Do not retry a refused request unchanged. The situations and their fixes are on the
Troubleshooting page,
https://docs.cadlag-quant.com/1.2.0/guides/troubleshooting/. For the
instance itself, `./cadlag status` shows its state and `./cadlag logs` the
services' logs.

## Packages

| Distribution | Import | What it holds |
| --- | --- | --- |
| `cadlag-sdk` | `cadlag_sdk` | API clients, base classes, feature tools, test fixtures and the `cadlag` CLI |
| `cadlag-ce` | `cadlag_ce` | The research platform server |
| `cadlag-starter` | `cadlag_starter` | Example models, trainers, strategies, feature builders, data and a notebook |
| `cadlag-quant` | none | Installs the three packages above at one version |

### `cadlag_sdk`

The package root exports `CadlagClient`, `AsyncCadlagClient`,
`BaseStrategy`, `OrderIntent`, `BaseModel`, `BaseTrainer`, `BaseLoss`,
`BaseFeatureBuilder`, `FeatureConfig`, `LabelSpec`, `BaseLabelBuilder` and
`compose_labels`.

- **Clients.** `CadlagClient(base_url="http://localhost:8000")` is a context
  manager; `AsyncCadlagClient` is its `async with` counterpart. Each API area is
  a property: `strategies`, `models`, `datasets`, `feature_sets`,
  `validation`, `backtest`, `deployments`, `live`, `pipeline`, `label_sets`,
  `data`, `audit`, `experiments`, `risk` and `config`, plus `health()`.
- **Features.** `cadlag_sdk.features` holds `FeatureConfig`,
  `discover_feature_builders`, `compose_features` and
  `check_builder_conformance`.
- **Testing.** `cadlag_sdk.testing` provides pytest fixtures for your own
  plugins.
- **CLI.** `cadlag` is the SDK's command. Installed packages add commands
  through the `cadlag.cli` entry-point group. Its research commands and
  `cadlag mcp` are described in "Research commands and the MCP server" above.

### `cadlag_ce`

The server is the FastAPI application `cadlag_ce.server:app`. Settings come
from environment variables that start with `CADLAG_`. Agents normally use it
through the SDK clients or the REST API rather than by importing it.

### `cadlag_starter`

Examples registered through entry points: models in `cadlag.models`
(`cadlag_starter.models:list_models`), strategies in `cadlag.strategies`
(`cadlag_starter.strategies:list_strategies`) and feature builders in
`cadlag.features` (`cadlag_starter.features:list_feature_builders`). The
trainers are in `cadlag_starter.trainers`, and
`cadlag_starter/examples/sdk_demo.ipynb` walks through the whole flow in paper
mode.

## Contracts for your own code

Publish your own plugins through the same entry-point groups:
`cadlag.models`, `cadlag.strategies` and `cadlag.features`.

**Strategy** (`cadlag_sdk.BaseStrategy`). Implement
`on_prediction(prediction, bar, positions, portfolio)`, which returns a list of
`cadlag_sdk.OrderIntent` objects (possibly empty), and the class methods
`get_default_params()`, `get_strategy_info()` (at least `name`, `version` and
`description`) and `validate_params(params)`. `on_init(context)` stores the
platform context on `self.context`, and `self.context.get_params(bar.timestamp)`
returns the parameters in force. `on_rule_signal`, `on_bar_without_prediction`
and `get_optimizable_params` are optional and default to doing nothing. Register
a strategy with `adapter_class` set to its dotted class path.

**Model** (`cadlag_sdk.BaseModel`). Implement `load(path)`, `predict(data)`,
`predict_batch(data, batch_size=32)` and `get_model_info()`.

**Trainer** (`cadlag_sdk.BaseTrainer`). Implement `configure(config)`,
`build_model()`, `fit(train_data, val_data, callbacks=None)` returning a
`TrainingResult`, `save(artifact_dir)` returning an `ArtifactManifest`, and
`load(artifact_dir)`. The platform calls them in the order `configure`,
`build_model`, `fit`, `save`. `TrainingResult` and `ArtifactManifest` are in
`cadlag_sdk.trainers.base`.

**Feature builder** (`cadlag_sdk.BaseFeatureBuilder`). Set `prefixes` to the
group-key prefixes the builder handles; the longest matching prefix wins.
Implement `build(data, group_key, settings)`. `data` has a sorted, unique
`DatetimeIndex` and at least `open`, `high`, `low`, `close` and `volume`
columns. Return a frame on `data.index` with exactly the settings' declared
names. Leading rows may be NaN while a feature warms up, and every later value
must be finite. A value may depend only on its own row and earlier rows. Check
a builder with `cadlag_sdk.features.check_builder_conformance`.

## Documentation

- Docs: https://docs.cadlag-quant.com/1.2.0/
- Index for agents: https://docs.cadlag-quant.com/1.2.0/llms.txt
- OpenAPI description of the REST API:
  https://docs.cadlag-quant.com/1.2.0/rest/openapi.json

These links point to the docs for this release. The same sources are in
`docs/` and `docs/rest/openapi.json` in this repository.

## Run the tests

`cadlag test` runs the tests that the installed Cadlag packages ship, and says
so when they ship none. The repository's tests run from a clone:

```bash
python -m pip install ./cadlag-sdk ./cadlag-ce ./cadlag-starter ./cadlag-quant
python -m pip install pytest pytest-asyncio nbformat nbconvert ipykernel
python -m pytest cadlag-sdk/tests
python -m pytest cadlag-starter/tests
```

Run the server acceptance tests from the clone root against the running
Docker instance. They use paper mode and write import files that the server
must be able to read. Use a fresh temporary directory in the instance's
workspace. If you moved the workspace, use the absolute path printed by
`./cadlag-docker/cadlag status`. If you changed the port, use the API
address printed by `./cadlag up`.

```bash
workspace="${CADLAG_HOME:-$HOME/cadlag}/work"
acceptance_tmp=$(mktemp -d "$workspace/acceptance.XXXXXXXX") &&
  TMPDIR="$acceptance_tmp" CADLAG_ACCEPTANCE_BASE_URL=http://127.0.0.1:8000 \
  python -m pytest -ra cadlag-ce/platform/tests/acceptance
```

Check the summary for skips. A skipped test did not run. The live tests
skip if the API address is unset or the API is unreachable.
