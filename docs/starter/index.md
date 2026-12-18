# Cadlag Starter

Cadlag Starter is the Apache-2.0 example package for Cadlag, a quantitative
research platform. Cadlag 1.1.0 is a public beta. Requires Python 3.11 or 3.12.

## What it holds

- **A sample.** A deterministic synthetic OHLCV sample, loaded with
  `cadlag_starter.data.load_sample_ohlcv()`.
- **Feature builders.** `raw_` returns, `ta_SMA` and `ta_RSI` in plain pandas;
  `ta_MACD`, `ta_ATR` and `ta_BBANDS` with TA-Lib (extra `ta`); `sk_TREND` with
  scikit-learn (extra `sklearn`); and an SMA/RSI feature recipe,
  `cadlag_starter.features.sma_rsi.feature_config_payload()`.
- **A label builder.** `cadlag_starter.labels:LargeMoveDirection` labels
  whether `source` is higher `bars_ahead` bars after a one-bar move of at least
  `threshold`, up or down. On the sample, `threshold` 0.002 with `bars_ahead` 2
  finds moves of both directions.
- **Models, trainers and strategies.** Small TensorFlow and PyTorch LSTM models
  with their trainers, a scikit-learn random forest, and the strategies
  `threshold_ml` and `sma_crossover`.
- **A notebook.** `cadlag_starter/examples/sdk_demo.ipynb` runs the end-to-end
  workflow through the SDK, from ingest to a paper deployment.
- **An MT5 command** (optional). `cadlag-starter-ingest-mt5` ingests a symbol's
  bars from a server whose MT5 broker is set up.

## Where it runs

The Cadlag Docker bundle preinstalls Starter in the server, so the server finds
its builders, models and strategies with no install step. A pip install gives
the packages and the client, not a running server: the Install page,
https://docs.cadlag-quant.com/latest/getting-started/install/, sets up both.

## Install the client

```bash
python -m pip install "cadlag-sdk==1.1.0" "cadlag-starter==1.1.0"
```

Add the extras your environment needs. PyTorch installs first from its CPU
index; TensorFlow installs on Python 3.11 only.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install "cadlag-starter[pytorch]==1.1.0"
python -m pip install "cadlag-starter[tensorflow]==1.1.0"
python -m pip install "cadlag-starter[ta,sklearn]==1.1.0"
```

## Run the notebook

Copy the notebook into the instance's `work/` directory, set
`CADLAG_STARTER_DEMO_LIVE=1` (and `CADLAG_BASE_URL` for another port) and run
it from there; without the flag it is an offline preview that sends nothing.
The Starter walkthrough,
https://docs.cadlag-quant.com/latest/getting-started/starter-walkthrough/,
goes through it step by step.

## Load the sample

```python
from cadlag_starter.data import load_sample_ohlcv

bars = load_sample_ohlcv()
print(bars.head())
```

## API reference

::: cadlag_starter

## Subpackages

- [cadlag_starter.data](data.md)
- [cadlag_starter.features](features.md)
- [cadlag_starter.labels](labels.md)
- [cadlag_starter.models](models.md)
- [cadlag_starter.scripts](scripts.md)
- [cadlag_starter.strategies](strategies.md)
- [cadlag_starter.trainers](trainers.md)
