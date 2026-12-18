# Beta status and known issues


## What beta means

Cadlag 1.1.0 is a public beta. The end-to-end workflow works on the limits below: you start an instance, run the Starter notebook on sample data and reach a paper deployment, which you watch and stop. This release ships with the known issues listed here. A later release may change interfaces and may not run an instance of this one, so keep backups and your own copy of `work/`.

## Limits

- **Host.** The Docker bundle runs on x86-64 Linux, WSL2 included, with Docker that is not rootless. There is no arm64 build and no prebuilt image: the first start builds the image.
- **Access.** The API listens on `127.0.0.1` only and has no authentication. Remote access is not supported.
- **Upgrades.** This release promises no upgrade that keeps an instance's data.
- **Python.** The client runs on Python 3.11 or 3.12. The TensorFlow extra installs on Python 3.11 only.
- **Compute.** The bundle's TensorFlow and PyTorch run on the CPU. Training runs on the server, and the bundle has no notebook service: Jupyter runs in your host client.
- **Backups.** A backup stops the instance while it runs and does not hold `work/`.
- **Deployments.** A deployment runs one strategy chain. The built-in broker, Phantom, lists three symbols: `PHANTOM_EURUSD`, `PHANTOM_AAPL` and `PHANTOM_ES`.
- **MetaTrader 5.** Netting accounts and symbols with linear profit only. The Install page, https://docs.cadlag-quant.com/latest/getting-started/install/, describes its set-up.
- **Your code.** Your builders, trainers and strategies run with the server's own file access, so run only code you trust. Cadlag records the source of your own label builders only.
- **Maintenance.** The maintenance commands run in the instance's container through `docker exec`; the launcher has no command for them.
- **Reference.** Most operations in the REST API reference have no description.

## Known issues

| Issue | What to do |
|---|---|
| Some bad requests answer with a server error (500) or a conflict (409) where a refusal of the request (422) is meant. | Nothing was stored; fix the request. |
| Some requests drop a field they do not know without a warning: registering a feature set or a risk profile, a validation run and an ingest. | Check field names against the REST reference. |
| A training or validation request with an unknown `framework`, or with a reference that does not exist, is accepted, and its run ends `FAILED`. | Read the run's error. |
| Some values out of range are accepted: a negative `feature_lookback` or `initial_cash`, a risk profile's out-of-range limits, and a read-back whose end is before its start. | Check the values before you send them. |
| A file ingest in keep mode stores the whole file and does not apply its `start_date` and `end_date`. | Cut the file to the range first. |
| A feature set version that fails says `FAILED` without its reason. | The reason is in the Cadlag log, `./cadlag logs cadlag`. |
| The MT5 broker can show as connected for orders when its bridge cannot be reached. | Rely on `data_connected` in the broker list. |
| The default fill costs of 10 bps spread and 5 bps slippage are far above a retail FX spread. | Pass `fill_sim_config` with your own costs and check `fill_applied` in the result. |
| Recursive indicators, such as RSI, start again on each data partition, so their values near its start differ slightly from those on a continuous history. | — |
| Automated trading validation requires 30 closed trades by default. With no closed trades, the profit factor check fails even if you set the minimum to zero. Win rate does not determine promotion. | — |
| A training request's `validation_config` applies to that run's own check only; a chained validation judges at the default thresholds. | See the note on validation in the [ML trading guide](ml-trading-development-and-deployment.md). |
| A filed validation report is stored as filed: nothing checks it against the run it names. | — |
| A standalone validation run judges the whole frozen dataset version, at the default costs. | Freeze a dataset version of just the range to judge. |
| Two Cadlag installs on one broker account cannot tell their orders and positions apart. | Run one install per broker account. |
| On MT5, a recent deal on a symbol the broker no longer lists stops fill recording for the account's sessions. | — |
| The package install of `work/requirements.txt` misses some changes: a dependency that a local package reads from a file other than `pyproject.toml`, `setup.py` or `setup.cfg`, and a new commit of a local Git requirement. | Change `work/requirements.txt`, then `./cadlag restart`. |
| A parameter sweep runs combinations that the strategy's `validate_params` would refuse. | — |
| Starter's sample is refused when you ingest it as Parquet. | Ingest it as CSV, as the notebook does. |
| Training the Starter model again on the same sample can give very different scores and backtest results. | — |
| Prices in the Starter sample start near 100. For the same symbol, Phantom's paper stream starts near 1.08 and can stamp bars ahead of the current time. | Avoid comparing paper PnL directly with backtest PnL. |
| Starter run names use the host's local time. Backup names use UTC. | Convert both times to the same time zone before comparing them. |
| A refused paper or live start leaves a deployment in `ERROR` in the deployment list. | Nothing runs in it; ignore it. |
| On the first `./cadlag up` build, Docker can print the harmless warning `InvalidDefaultArgInFrom`. | Ignore this warning. |
| The launcher checks no disk space before the first build, so a full disk shows as Docker's or pip's own error. | Free about 850 MB; see [Troubleshooting](troubleshooting.md). |
| A database that an older build wrote is refused with a message that calls it ahead of this release. | See [Troubleshooting](troubleshooting.md). |
| After a restart, a paper session whose symbol its broker no longer lists goes to `ERROR` with no reason on the session. | The reason is in the Cadlag log. |
| The SDK does not compare its version with the server's, so a mismatch fails in whichever call differs first. | Compare `client.health()["version"]` with `cadlag_sdk.__version__`. |
| After a restart, a paper or live session runs its strategy file as it is then, under its validated run, and nothing records the change. | Do not edit a strategy file that a session trades. |
| Some settings have no effect in this release, and setting one gives no message. | The [Settings reference](../reference/settings.md) says so for each. |

## Reporting a problem

Open an issue at https://github.com/cadlag-quant/cadlag/issues. Give the Cadlag version (`./cadlag status` shows the bundle's and the running image's), your Python version and operating system, the steps that reproduce the problem, and what you expected and what happened, with the message you saw. Report a security problem by email to security@cadlag.pro, never in a public issue.
