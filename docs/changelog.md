# Changelog

## 1.2.0 - Minor release

### Action required

- Back up and follow the ML trading guide's upgrade steps; a kept `platform.yaml` needs the whole new `pipeline.validation_defaults` block, or the server does not start.
- Only validation passes at the default criteria or stricter count for `LIVE` promotion, live starts and recovery; validate looser versions again.
- A real-money account needs `account_environment` and `expected_account_id` in the broker's settings, or live starts are refused; MetaTrader 5 needs bridge 1.1.2 or later.
- Strategy orders must use their bar's symbol and time, with any `stop_loss` above zero, and a trainer's `val_data` is now the end of the training split.

### Added

- New `cadlag` research and paper-trading commands give JSON output, and with the `mcp` extra, `cadlag mcp` offers them to AI agents without live trading.
- Live orders are saved before sending, show `broker_metadata` instead of `magic_number`, and are checked with the broker every minute; an unknown outcome, position difference or account change pauses sessions.
- Failed feature and label versions, deployments and sessions, and sessions the platform pauses, show their reason; the SDK warns when the server runs another version.

### Changed

- Validation must beat simple baselines by default, refuses unknown keys and `extras`, takes an optional date window and costs, and refuses overlap with the training range.

### Fixed

- Fixed MetaTrader 5 fees and swaps in live cash, a restore that could remove existing data, runs stuck after a crash, and ignored prediction run cancels.
- All packages are versioned 1.2.0 in lockstep.

## 1.1.2 - Patch release

- Action required: correct risk profiles with a lot size below 1e-8 or a commission per lot above 1e9; they are refused, and their deployments stop at start.
- Invalid requests, such as out-of-range validation thresholds, malformed IDs or dates, values that cannot be stored, and deeply nested bodies, now get client errors.
- Improved reliability of trading, backtests and training: no repeated bars or lost signals after a restart, no lost backtest files, and no stuck experiments or discarded models.
- All packages are versioned 1.1.2 in lockstep.

## 1.1.1 - Patch release

- Action required: deployments with negative fill costs, a lot size of zero or less, or spread plus slippage of 10,000 basis points stop at start; correct the profile and validate again.
- Action required: validation now includes the last day and fails runs beyond the drawdown limit; earlier passes still count, so validate a new strategy version.
- Action required: predictions materialised earlier for a dataset version other than the feature set's are still returned; do not use them, and materialise them again.
- Fixed requests, trading and installs: invalid requests get client errors before work starts, starts refuse changed strategy code, exits pass the drawdown rule, and installed CE finds its migrations.
- All packages are versioned 1.1.1 in lockstep.

## 1.1.0 - Minor release

### Action required

- Training requires `label=` and rejects `target_column`, and Cadlag records verifiable label versions separately from features for each model it trains.
- Order quantities are in units on every broker, not lots; order intents accept no `take_profit`, and `stop_loss` only sizes the order.
- MetaTrader 5 needs bridge 1.1 or later and the broker's `server_timezone` set to the MT5 server clock; stored times are then true UTC.
- Starts refuse symbols their broker does not list; live starts refuse unsuitable accounts and symbols; parameters differing from the validated run need the confirmed revision.
- The CE licence permits free production use only to an individual trading their own accounts, under its conditions; other production use needs a commercial licence.
- The packages require Python 3.11 or 3.12, and Starter's TensorFlow extra installs on Python 3.11 only.

### Added

- Market data ingest can replace stored bars with corrected data, and a maintenance command purges the replaced data.
- The Docker bundle is a persistent single-user instance with backup, restore, safe start and extra Python packages; it promises no upgrade that keeps data.

### Changed

- Sharpe, Sortino and Calmar ratios are annualised by each run's own bar frequency.
- All packages are versioned 1.1.0 in lockstep.

## 1.0.9 - Patch release

- SDK strategy hooks now receive the bar, open positions and portfolio state; overrides of `on_prediction`, `on_rule_signal` and `on_bar_without_prediction` need updating.
- Strategies built on the SDK now run in the engine, and the API rejects invalid requests, including unknown strategy fields, with client errors.
- Feature sets can declare how their training label is built, and training refuses a target column that does not match the label.
- Fixed market data and pipeline runs: each bar is stored once, reads return UTC timestamps, validation uses validation data, and failed runs report their error.
- All four packages are versioned 1.0.9 in lockstep.

## 1.0.8 - Patch release

- Creating a deployment now requires `mode` ("live" or "paper"); a request without it is rejected instead of starting live trading.
- Fixed orders sent through MetaTrader 5 being rejected by the terminal.
- `cadlag-ce` now includes type information, so type checkers such as mypy check code that imports it.
- All four packages are versioned 1.0.8 in lockstep.

## 1.0.7 - Patch release

- Backtest results record the settings each run used; promotion-grade runs and live starts verify file hashes and warn when parameters differ from the validated run.
- Live trading resolves strategy configuration the same way as backtests and no longer falls back to a default rule set.
- QuestDB credentials are now configurable, the Starter sample symbol is now `CADLAGDEMO`, and CE includes its full license text.
- Models registered before 1.0.7 must be registered and validated again before promotion-grade runs or new live starts.
- All four packages are versioned 1.0.7 in lockstep.

## 1.0.6 - Patch release

- Initial public release of Cadlag CE, the SDK, Starter and the `cadlag-quant` umbrella package, which installs all three at matching versions.
- The SDK provides API clients, base classes and the `cadlag` CLI; Starter provides example models, strategies, sample data and a notebook walkthrough.
- The Docker bundle provides a local evaluation environment with non-persistent data and an API reachable only from the local host.
- Feature builders can be added through provider packages without changing the SDK; Starter includes TA-Lib and scikit-learn examples.
- All four packages are versioned 1.0.6 in lockstep.
