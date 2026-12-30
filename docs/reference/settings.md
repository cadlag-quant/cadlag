# Settings

The server reads these settings classes. Each table lists a class's fields. On the Docker bundle, of the instance's `.env` only the settings that the [Install page](../getting-started/install.md) names reach the server; another variable added to `.env` has no effect.

## `ServerSettings`

Environment prefix: `CADLAG_SERVER_`

| Field | Type | Default | Description |
|---|---|---|---|
| `host` | `str` | `'0.0.0.0'` | Address the API server listens on when `cadlag instance start` starts it. |
| `port` | `int` | `8000` | Port the API server listens on when `cadlag instance start` starts it. |
| `safe_start` | `bool` | `False` | Start without connecting brokers, starting the model watcher or recovering deployments, and refuse deployment and session writes. |
| `cors_origins` | `list[str]` | `[]` | Browser origins allowed to call the API from another origin (CORS). |

## `PostgresSettings`

Environment prefix: `CADLAG_DATABASE_POSTGRESQL_`

| Field | Type | Default | Description |
|---|---|---|---|
| `url` | `str` | `'postgresql+asyncpg://cadlag:${CADLAG_PG_PASSWORD}@postgres:5432/cadlag'` | URL of the PostgreSQL database that the server, the maintenance commands and the schema migrations connect to. |
| `pool_size` | `int` | `20` | Largest number of connections that the PostgreSQL connection pool of the server, or of a maintenance command, opens. |

## `QuestDBSettings`

Environment prefix: `CADLAG_DATABASE_QUESTDB_`

| Field | Type | Default | Description |
|---|---|---|---|
| `host` | `str` | `'questdb'` | Host name of the QuestDB server. |
| `port` | `int` | `9009` | Port for writes to QuestDB over Influx Line Protocol (ILP). |
| `http_port` | `int` | `9000` | Port of QuestDB's HTTP endpoint, which the server's health check probes. |
| `pg_port` | `int` | `8812` | Port of QuestDB's PostgreSQL wire endpoint, which every SQL connection to QuestDB uses. |
| `pg_user` | `str` | `'admin'` | User name for QuestDB's PostgreSQL wire endpoint. |
| `pg_password` | `SecretStr` | `SecretStr('**********')` | Password for QuestDB's PostgreSQL wire endpoint. |

## `StorageSettings`

Environment prefix: `CADLAG_STORAGE_`

| Field | Type | Default | Description |
|---|---|---|---|
| `parquet_root` | `str` | `'/var/lib/cadlag/lakehouse'` | Root folder of the Parquet lakehouse: bars, dataset snapshots, features, models, predictions and backtest results are written under it. |
| `model_artifacts` | `str` | `'/var/lib/cadlag/lakehouse/models'` | Folder the instance checks for data and the development reset empties. Registry cleanup may delete files inside this folder. Models are written under `parquet_root`. |
| `snapshots` | `str` | `'/var/lib/cadlag/lakehouse/snapshots'` | Folder the instance checks for data and the development reset empties. Registry cleanup protects this folder and its ancestors. Dataset snapshots are written under `parquet_root`. |
| `features` | `str` | `'/var/lib/cadlag/lakehouse/features'` | Folder the instance checks for data and the development reset empties. Registry cleanup may delete files inside this folder. Features are written under `parquet_root`. |
| `predictions` | `str` | `'/var/lib/cadlag/lakehouse/predictions'` | Folder the instance checks for data and the development reset empties. Registry cleanup may delete files inside this folder. Predictions are written under `parquet_root`. |
| `labels` | `str` | `'/var/lib/cadlag/lakehouse/labels'` | Folder the label files of label set versions are written under. |

## `BrokerConfig`

Base configuration for a broker provider.

Environment prefix: none

| Field | Type | Default | Description |
|---|---|---|---|
| `type` | `str` | required | Broker type: `mt5` or `phantom`. |
| `enabled` | `bool` | `True` | Whether the server connects this broker at startup. |
| `server_timezone` | `str` | `'UTC'` | Clock of the broker server's times: an IANA time zone such as `UTC`, or one followed by a signed whole-hour offset such as `America/New_York+7`. |
| `account_environment` | `Optional[Literal['demo', 'real', 'simulated']]` | `None` | Kind of account you mean to trade: `demo`, `real` or `simulated`. When it is set, a live start on another kind of account is refused. A live start on real money needs this key and `expected_account_id`. |
| `expected_account_id` | `str \| None` | `None` | ID of the account you mean to trade, as the broker gives it (an MT5 login). When it is set, a live start on another account is refused, and running live sessions pause when the broker changes to another account. |

## `MT5BrokerConfig`

MT5-specific broker configuration.

Environment prefix: none

| Field | Type | Default | Description |
|---|---|---|---|
| `type` | `str` | required | Broker type: `mt5` or `phantom`. |
| `enabled` | `bool` | `False` | Whether the server connects this broker at startup. |
| `server_timezone` | `str` | `'UTC'` | Clock of the broker server's times: an IANA time zone such as `UTC`, or one followed by a signed whole-hour offset such as `America/New_York+7`. |
| `account_environment` | `Optional[Literal['demo', 'real', 'simulated']]` | `None` | Kind of account you mean to trade: `demo`, `real` or `simulated`. When it is set, a live start on another kind of account is refused. A live start on real money needs this key and `expected_account_id`. |
| `expected_account_id` | `str \| None` | `None` | ID of the account you mean to trade, as the broker gives it (an MT5 login). When it is set, a live start on another account is refused, and running live sessions pause when the broker changes to another account. |
| `bridge_url` | `str` | `''` | URL of the MT5 bridge the server connects to. |
| `bridge_api_key` | `str` | `''` | API key sent to the MT5 bridge; when empty, the value of the `MT5_BRIDGE_API_KEY` environment variable, if set. |
| `timeout` | `float` | `30.0` | Seconds to wait for a reply from the MT5 bridge; more than 0 and at most 86400, which is a day. |
| `health_check_interval` | `int` | `30` | Seconds between health checks of the MT5 connection. This release does not read this key, so setting it changes nothing. |
| `circuit_failure_threshold` | `int` | `5` | Failed MT5 bridge calls in a row that open the circuit breaker. This release does not read this key, so setting it changes nothing. |
| `circuit_reset_seconds` | `int` | `60` | Seconds an open circuit breaker waits before it tries the MT5 bridge again. This release does not read this key, so setting it changes nothing. |
| `reconnect_delays` | `list[int]` | `[5, 10, 30]` | Seconds to wait before each reconnect attempt to the MT5 bridge. This release does not read this key, so setting it changes nothing. |

## `BrokersSettings`

Multi-broker configuration loaded from the brokers: YAML section.

Environment prefix: none

| Field | Type | Default | Description |
|---|---|---|---|
| `default_broker` | `str` | `'phantom'` | ID of the broker a deployment uses when its configuration names none, set by the top-level `default_broker` key; it must be one of the configured brokers. |
| `configs` | `dict[str, BrokerConfig]` | `{}` | The brokers by ID, from the `brokers` section; each entry's `type` selects its settings. |

## `ExecutionSettings`

Environment prefix: `CADLAG_EXECUTION_`

| Field | Type | Default | Description |
|---|---|---|---|
| `max_concurrent_backtests` | `int` | `3` | Most backtests that run at once; a further backtest request is refused until one finishes. |
| `default_initial_cash` | `float` | `10000.0` | Starting cash of a backtest when neither its request, its strategy nor its risk profile sets one. |
| `inference_pool_workers` | `int` | `2` | Number of threads that run the model predictions of live and paper sessions. |

## `TrainingDefaultsSettings`

Values a training run uses for each training setting its request leaves out.

Environment prefix: `CADLAG_PIPELINE_TRAINING_DEFAULTS_`

| Field | Type | Default | Description |
|---|---|---|---|
| `epochs` | `int` | `100` | Training epochs when the request sets none; greater than 0. |
| `batch_size` | `int` | `32` | Rows per training batch when the request sets none; greater than 0. |
| `learning_rate` | `float` | `0.001` | Learning rate when the request sets none; greater than 0. |
| `window_size` | `int` | `1` | Consecutive rows in one model input when the request sets none; greater than 0. |
| `device` | `Literal['auto', 'cpu', 'cuda']` | `'auto'` | Training device when the request sets none: `cpu`, `cuda`, or `auto`, which uses CUDA when the framework sees a GPU and the CPU otherwise. |

## `ValidationDefaultsSettings`

Criteria a validation gate applies for each criterion the request leaves out.

Environment prefix: `CADLAG_PIPELINE_VALIDATION_DEFAULTS_`

| Field | Type | Default | Description |
|---|---|---|---|
| `predictive` | `dict[str, Any]` | `{'beat_majority_class': True, 'beat_naive_forecast': True, 'min_accuracy': None, 'min_f1': None, 'min_precision': None, 'min_recall': None, 'min_r_squared': None, 'max_mae': None, 'max_rmse': None, 'max_accuracy': 0.95, 'max_r_squared': 0.99, 'max_overlap_bars': 0}` | Criteria of the predictive report, by name; null switches a criterion off. |
| `standard` | `dict[str, Any]` | `{'min_sharpe': 0.5, 'max_drawdown': 0.25, 'min_profit_factor': 1.1, 'min_total_trades': 30, 'min_win_rate': None, 'min_total_return': None}` | Criteria of the trading report under the standard policy, by name; null switches a criterion off. |
| `holding` | `dict[str, Any]` | `{'min_sharpe': 0.5, 'max_drawdown': 0.25, 'min_profit_factor': None, 'min_total_trades': None, 'min_win_rate': None, 'min_total_return': None}` | Criteria of the trading report under the holding policy, by name; null switches a criterion off. |

## `PipelineSettings`

Environment prefix: `CADLAG_PIPELINE_`

| Field | Type | Default | Description |
|---|---|---|---|
| `max_concurrent_trainings` | `int` | `1` | Most training runs at once; a further training request is refused until one finishes. |
| `training_defaults` | `TrainingDefaultsSettings` | `TrainingDefaultsSettings` defaults | Values a training run uses for each training setting its request leaves out. |
| `validation_defaults` | `ValidationDefaultsSettings` | `ValidationDefaultsSettings` defaults | Criteria a validation gate applies for each criterion the request leaves out. |

## `LabelsSettings`

Environment prefix: `CADLAG_LABELS_`

| Field | Type | Default | Description |
|---|---|---|---|
| `conformance_check_rows` | `int` | `5` | Rows on which the label look-ahead check runs when a training request sets no `label_check_rows`; at least 2. |

## `ModelWatcherSettings`

Environment prefix: `CADLAG_MODEL_WATCHER_`

| Field | Type | Default | Description |
|---|---|---|---|
| `scan_path` | `str` | `'/var/lib/cadlag/lakehouse/models'` | Folder the model watcher watches; a model folder whose `config.json` appears under it is registered. |

## `LoggingSettings`

Environment prefix: `CADLAG_LOGGING_`

| Field | Type | Default | Description |
|---|---|---|---|
| `level` | `str` | `'INFO'` | Lowest level of log entries written: `DEBUG`, `INFO`, `WARNING` or `ERROR`. |
| `format` | `str` | `'json'` | Log format: `json`, or `console` for readable text. |
| `file` | `str \| None` | `None` | Path of a file that gets the same log entries as the standard output; none writes no file. |

## `RetentionSettings`

Environment prefix: `CADLAG_RETENTION_`

| Field | Type | Default | Description |
|---|---|---|---|
| `questdb_hot_days` | `int` | `90` | An automatically routed read takes bars newer than this many days from QuestDB and older ones from Parquet; also the default and lowest age that `cadlag maintenance purge-questdb` drops. |
| `prediction_cache_days` | `int \| None` | `None` | Age in days past which `cadlag maintenance purge-predictions` and `purge-registry` delete the prediction cache's PostgreSQL rows when no `--older-than` is given. Their Parquet copies stay. A null or missing value disables this age cutoff. When `purge-registry` deletes a retired model, an archived dataset or an archived feature set, it also deletes that entry's rows older than the registry cutoff (`registry_retention_days` or `--older-than`), even rows younger than this age. |
| `registry_retention_days` | `int` | `180` | Age in days past which `cadlag maintenance purge-registry` may delete a registry entry in a final status: a retired or archived version, a finished pipeline run, or a stopped session or deployment, when no `--older-than` is given. |

## `OhlcvSettings`

Environment prefix: `CADLAG_OHLCV_`

| Field | Type | Default | Description |
|---|---|---|---|
| `lock_wait_seconds` | `float` | `300.0` | Seconds an OHLCV operation waits for a busy lock on its symbol and interval before it is refused; greater than 0. |
| `questdb_sync_seconds` | `float` | `10.0` | Seconds to wait for QuestDB to show the bars of a replace before its range is left for a later resync; greater than 0. |

## `Settings`

Top-level Cadlag CE settings.

Environment prefix: none

| Field | Type | Default | Description |
|---|---|---|---|
| `server` | `ServerSettings` | `ServerSettings` defaults | Settings of the `server` section of `platform.yaml`. |
| `postgres` | `PostgresSettings` | `PostgresSettings` defaults | Settings of the `database.postgresql` section of `platform.yaml`. |
| `questdb` | `QuestDBSettings` | `QuestDBSettings` defaults | Settings of the `database.questdb` section of `platform.yaml`. |
| `storage` | `StorageSettings` | `StorageSettings` defaults | Settings of the `storage` section of `platform.yaml`. |
| `brokers` | `BrokersSettings` | `BrokersSettings` defaults | Settings of the `brokers` section and the `default_broker` key of `platform.yaml`. |
| `execution` | `ExecutionSettings` | `ExecutionSettings` defaults | Settings of the `execution` section of `platform.yaml`. |
| `pipeline` | `PipelineSettings` | `PipelineSettings` defaults | Settings of the `pipeline` section of `platform.yaml`. |
| `labels` | `LabelsSettings` | `LabelsSettings` defaults | Settings of the `labels` section of `platform.yaml`. |
| `model_watcher` | `ModelWatcherSettings` | `ModelWatcherSettings` defaults | Settings of the `model_watcher` section of `platform.yaml`. |
| `logging` | `LoggingSettings` | `LoggingSettings` defaults | Settings of the `logging` section of `platform.yaml`. |
| `retention` | `RetentionSettings` | `RetentionSettings` defaults | Settings of the `retention` section of `platform.yaml`. |
| `ohlcv` | `OhlcvSettings` | `OhlcvSettings` defaults | Settings of the `ohlcv` section of `platform.yaml`. |

## `PhantomBrokerConfig`

Full configuration for the Phantom in-process synthetic broker.

Environment prefix: none

| Field | Type | Default | Description |
|---|---|---|---|
| `type` | `str` | required | Broker type: `mt5` or `phantom`. |
| `enabled` | `bool` | `True` | Whether the server connects this broker at startup. |
| `server_timezone` | `str` | `'UTC'` | Startup checks the broker server clock format. Phantom does not read this key during replay. Its bars are in UTC, with trading hours from each instrument's `session`. |
| `account_environment` | `Optional[Literal['demo', 'real', 'simulated']]` | `None` | Kind of account you mean to trade: `demo`, `real` or `simulated`. When it is set, a live start on another kind of account is refused. A live start on real money needs this key and `expected_account_id`. |
| `expected_account_id` | `str \| None` | `None` | ID of the account you mean to trade, as the broker gives it (an MT5 login). When it is set, a live start on another account is refused, and running live sessions pause when the broker changes to another account. |
| `seed` | `int` | `42` | Seed of the synthetic prices: the same seed and instrument settings give the same bars. |
| `timezone` | `str` | `'UTC'` | IANA time zone of an `equities_rth` instrument's trading hours when its `session` names none. `always_on` and `fx_24x5` sessions do not read it. |
| `replay_mode` | `Literal['as_fast_as_possible', 'accelerated', 'realtime']` | `'as_fast_as_possible'` | How fast a bar stream runs: `as_fast_as_possible` waits for no bar, `accelerated` waits a bar's length divided by `speedup`, and `realtime` a bar's full length. A request for past bars never waits. |
| `speedup` | `float` | `1.0` | How many times faster than real time an `accelerated` bar stream runs; a value below 0.001 counts as 0.001. Other replay modes do not read it. |
| `drop_submit_response` | `bool` | `False` | Test switch, off in normal use. When on, Phantom keeps each order it is sent and then reports a lost connection instead of answering. |
| `account_id` | `str` | `'phantom-001'` | ID of the Phantom account, which a live session records when it starts. |
| `initial_balance` | `float` | `100000.0` | Balance, equity and free margin the account starts with at each server start, in `currency`; above 0. |
| `currency` | `str` | `'USD'` | Three-letter uppercase currency code, such as `USD`, of the account and of every instrument. |
| `leverage` | `int` | `30` | Leverage the account reports, 1 or more. Phantom does not use it: the margin a position holds comes from its instrument's `margin_rate`. |
| `instruments` | `list[dict[str, Any]]` | `[{'symbol': 'PHANTOM_EURUSD', 'asset_class': 'fx', 'start_price': 1.08, 'volatility': 0.008, 'price_increment': 1e-05, 'lot_size': 100000, 'commission_rate': 2e-05, 'commission_per_lot': 0.0, 'margin_rate': 0.0333, 'session': {'mode': 'fx_24x5'}}, {'symbol': 'PHANTOM_AAPL', 'asset_class': 'equity', 'start_price': 185.0, 'volatility': 0.02, 'price_increment': 0.01, 'lot_size': 1, 'commission_rate': 0.0005, 'commission_per_lot': 0.005, 'margin_rate': 0.25, 'session': {'mode': 'equities_rth', 'timezone': 'America/New_York'}}, {'symbol': 'PHANTOM_ES', 'asset_class': 'future', 'start_price': 5200.0, 'volatility': 0.012, 'price_increment': 0.25, 'lot_size': 1, 'commission_rate': 0.0, 'commission_per_lot': 2.5, 'margin_rate': 0.05, 'session': {'mode': 'equities_rth'}}]` | Instruments the broker lists and makes bars for, one mapping each. An entry needs `symbol` and may set `asset_class`, `start_price`, `drift`, `volatility`, `jump_intensity`, `jump_mean`, `jump_std`, `price_increment`, `lot_size`, `commission_rate`, `commission_per_lot`, `margin_rate` and `session`, which takes `mode` (`always_on`, `fx_24x5` or `equities_rth`), `timezone`, `rth_open`, `rth_close` and `holidays`. |
