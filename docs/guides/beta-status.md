# Beta status and known issues


## What beta means

Cadlag 1.1.2 is a public beta. The end-to-end workflow works on the limits below: you start an instance, run the Starter notebook on sample data and reach a paper deployment, which you watch and stop. This release ships with the known issues listed here. A later release may change interfaces and may not run an instance of this one, so keep backups and your own copy of `work/`.

## Limits

- **Host.** The Docker bundle runs on x86-64 Linux, WSL2 included, with Docker that is not rootless. There is no arm64 build and no prebuilt image: the first start builds the image.
- **Access.** The API listens on `127.0.0.1` only and has no authentication. Remote access is not supported.
- **Upgrades.** This release promises no upgrade that keeps an instance's data.
- **Python.** The client runs on Python 3.11 or 3.12. The TensorFlow extra installs on Python 3.11 only.
- **Compute.** The bundle's TensorFlow and PyTorch run on the CPU. Training runs on the server, and the bundle has no notebook service: Jupyter runs in your host client.
- **Backups.** A backup stops the instance while it runs and does not hold `work/`.
- **Deployments.** A deployment runs one strategy chain. The built-in broker, Phantom, lists three symbols: `PHANTOM_EURUSD`, `PHANTOM_AAPL` and `PHANTOM_ES`.
- **MetaTrader 5.** Netting accounts and symbols with linear profit only. The Install page, https://docs.cadlag-quant.com/1.1.2/getting-started/install/, describes its set-up.
- **Your code.** Your builders, trainers and strategies run with the server's own file access, so run only code you trust. Cadlag records the source of your own label builders only.
- **Maintenance.** The maintenance commands run in the instance's container through `docker exec`; the launcher has no command for them.
- **Reference.** Most operations in the REST API reference have no description.

## Known issues

| Issue | What to do |
|---|---|
| A few bad requests still answer with a server error (500) instead of a refusal of the request. | Nothing was stored; fix the request. |
| A feature set version that fails says `FAILED` without its reason. | The reason is in the Cadlag log, `./cadlag logs cadlag`. |
| The default fill costs of 10 bps spread and 5 bps slippage are far above a retail FX spread. | Pass `fill_sim_config` with your own costs and check `fill_applied` in the result. |
| Recursive indicators, such as RSI, start again on each data partition, so their values near its start differ slightly from those on a continuous history. | — |
| Automated trading validation requires 30 closed trades by default. With no closed trades, the profit factor check fails even if you set the minimum to zero. Win rate does not determine promotion. | — |
| A filed validation report is stored as filed: nothing checks it against the run it names. | — |
| A standalone validation run judges the whole frozen dataset version, at the default costs. | Freeze a dataset version of just the range to judge. |
| Two Cadlag installs on one broker account cannot tell their orders and positions apart. | Run one install per broker account. |
| On MT5, when a session's own recent deal is on a symbol the broker no longer lists, fill recording stops for that session. | — |
| The package install of `work/requirements.txt` misses some changes, among them a dependency that a local package's `setup.py` reads from another file and a new commit of a local Git requirement installed with `-e`. | Change `work/requirements.txt`, then `./cadlag restart`. |
| Starter's sample is refused when you ingest it as Parquet. | Ingest it as CSV, as the notebook does. |
| Training the Starter model again on the same sample can give very different scores and backtest results. | — |
| Prices in the Starter sample start near 100. For the same symbol, Phantom's paper stream starts near 1.08 and can stamp bars ahead of the current time. | Avoid comparing paper PnL directly with backtest PnL. |
| Starter run names use the host's local time. Backup names use UTC. | Convert both times to the same time zone before comparing them. |
| On the first `./cadlag up` build, Docker can print the harmless warning `InvalidDefaultArgInFrom`. | Ignore this warning. |
| The launcher checks no disk space before the first build, so a full disk shows as Docker's or pip's own error. | Free about 850 MB; see [Troubleshooting](troubleshooting.md). |
| After a restart, a paper session whose symbol its broker no longer lists goes to `ERROR` with no reason on the session. | The reason is in the Cadlag log. |
| The SDK does not compare its version with the server's, so a mismatch fails in whichever call differs first. | Compare `client.health()["version"]` with `cadlag_sdk.__version__`. |
| Some settings have no effect in this release, and setting one gives no message. | The [Settings reference](../reference/settings.md) says so for each. |

## Reporting a problem

Open an issue at https://github.com/cadlag-quant/cadlag/issues. Give the Cadlag version (`./cadlag status` shows the bundle's and the running image's), your Python version and operating system, the steps that reproduce the problem, and what you expected and what happened, with the message you saw. Report a security problem by email to info@cadlag-quant.com, never in a public issue.
