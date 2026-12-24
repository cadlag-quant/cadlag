# Write your own builder


The platform computes every feature through a feature builder, and every training label through a label builder. Starter and the SDK ship builders of both kinds. This page takes your own through the end-to-end workflow: a package in the instance's workspace, a feature builder and a label builder in it, the checks you run before you install it, the install on the server and in your client, a first run, and what an edit needs.

## A package in your workspace

Make a folder for the package in the instance's workspace, `work/`, so that the server can install it:

```text
work/
└── my-builders/
    ├── pyproject.toml
    ├── my_features.py
    └── my_labels.py
```

`pyproject.toml` names the two modules and publishes the feature builders under the `cadlag.features` entry-point group, which is where the platform finds them:

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "my-builders"
version = "0.1"
dependencies = ["cadlag-sdk", "pandas"]

[project.entry-points."cadlag.features"]
my_builders = "my_features:list_feature_builders"

[tool.setuptools]
py-modules = ["my_features", "my_labels"]
```

A label builder needs no entry point: a training request names it by its import path.

## A feature builder

A feature builder is a class that handles group keys with given prefixes, such as `ta_` or `sk_`. When several prefixes match a group key, the longest one wins, so a builder for `ta_MACD` takes that group from a builder for `ta_`. Subclass `BaseFeatureBuilder`, and publish a zero-argument callable that returns your builder instances:

```python
# file: my_features.py
import pandas as pd

from cadlag_sdk import BaseFeatureBuilder
from cadlag_sdk.features import FeatureBuildError


class RangeFeatureBuilder(BaseFeatureBuilder):
    """Rolling mean of the bar range relative to the close, for `my_RANGE`."""

    prefixes = ("my_",)

    def build(self, data, group_key, settings):
        if group_key != "my_RANGE":
            raise FeatureBuildError(f"group {group_key!r}: unsupported indicator")
        output = pd.DataFrame(index=data.index)
        for setting in settings:
            window = self.parameter(setting, "window")
            bar_range = (data["high"] - data["low"]) / data["close"]
            output[setting.name[0]] = bar_range.rolling(window, min_periods=window).mean()
        return output


def list_feature_builders():
    return [RangeFeatureBuilder()]
```

`build()` receives the full input frame (`open`, `high`, `low`, `close`, `volume` on a sorted UTC index) and returns one column per declared feature name, on the same index. Follow these rules:

- Leading rows may be NaN while a feature warms up. Every later value must be finite, or the computation fails and names the feature and timestamp.
- A value may depend only on its own row and earlier rows.
- Read the columns a setting lists in `source`, or document your default. `self.source_column(data, setting)` does this for one column, with `close` as the default. A missing column is an error.
- Raise `FeatureBuildError` for a group key or setting you do not support. Do not return an empty frame.

Run the conformance check in your client, from the folder that holds the module:

```python
from cadlag_sdk.features import check_builder_conformance
from cadlag_starter.data import load_sample_ohlcv
from my_features import RangeFeatureBuilder

sample = load_sample_ohlcv().set_index("timestamp")
check_builder_conformance(
    RangeFeatureBuilder(),
    sample,
    "my_RANGE",
    {"settings": [{"name": ["range_10"], "window": 10}]},
)
```

The check raises `FeatureConformanceError` if the output has the wrong names or index, holds invalid values after the warmup, or changes when later rows are added (look-ahead).

## A label builder

A label builder subclasses `BaseLabelBuilder`. Its `version` names the code: change it whenever you edit the module. `schema()` checks the params and says what the builder produces, and `build()` computes the label columns. This one labels each bar with the range of the next `bars_ahead` bars, as a fraction of the close:

```python
# file: my_labels.py
from collections.abc import Mapping
from typing import Any

import pandas as pd
from cadlag_sdk.labels import BaseLabelBuilder, LabelBuildError, LabelColumn, LabelSchema


class ForwardRange(BaseLabelBuilder):
    version = "1"

    def schema(self, params: Mapping[str, Any]) -> LabelSchema:
        for key in ("bars_ahead", "name"):
            if key not in params:
                raise LabelBuildError(f"ForwardRange params lack the required key {key!r}")
        for key in params:
            if key not in ("bars_ahead", "name"):
                raise LabelBuildError(f"ForwardRange params hold the unknown key {key!r}")
        return LabelSchema(
            columns=[LabelColumn(name=params["name"], type="float")],
            horizon=params["bars_ahead"],
            sampling="every_bar",
        )

    def build(self, data: pd.DataFrame, params: Mapping[str, Any]) -> pd.DataFrame:
        ahead = params["bars_ahead"]
        # The highest high and the lowest low of the next `ahead` bars: shift each row's window one bar forward.
        highest = data["high"][::-1].rolling(ahead).max()[::-1].shift(-1)
        lowest = data["low"][::-1].rolling(ahead).min()[::-1].shift(-1)
        return pd.DataFrame({params["name"]: (highest - lowest) / data["close"]}, index=data.index)
```

Compute its labels on the sample and check that no label reads past its `horizon`:

```python
from cadlag_sdk.labels import LabelSpec, check_label_builder_conformance, compose_labels

bars = sample[["open", "high", "low", "close", "volume"]]
spec = LabelSpec(name="my_range_2", builder="my_labels:ForwardRange", params={"bars_ahead": 2, "name": "range_2"})
labels = compose_labels(bars, spec)
print(int(labels["range_2"].notna().sum()), "of", len(labels), "rows have a label")
check_label_builder_conformance(bars, spec, check_rows=20)
```

Every row but the last two has a label. The [Training labels](training-labels.md) guide explains the schema, sampling, every check and its error, and the built-in builders.

## Install it

On the server: add the package to the workspace's requirements, then restart the instance from the release's `cadlag-docker/` directory. The restart installs it, editable, under the versions the image pins.

```bash
cd ~/cadlag/work
printf '%s\n' '-e ./my-builders' >> requirements.txt
```

```bash
./cadlag restart
```

In your client, the same package, so that your notebook can import it:

```bash
python -m pip install -e ~/cadlag/work/my-builders
```

Install it editable (`-e`) in both places. An editable install reads the files in `work/my-builders/`, so the server sees an edit to them; an install without `-e` is a copy, and neither the next request nor a restart applies an edit to it. If a requirement does not install, the server does not start; see [Troubleshooting](troubleshooting.md).

## Run it

Register a feature set that uses your feature builder, and build a version of it on a frozen dataset version, such as the one the Starter notebook made:

```python
from cadlag_sdk import CadlagClient

client = CadlagClient(base_url="http://127.0.0.1:8000")
definition = client.feature_sets.register(
    name="my_range_features",
    description="Bar range over 10 bars",
    feature_config={"groups": {"my_RANGE": {"settings": [{"name": ["range_10"], "window": 10}]}}},
)
version = client.feature_sets.create_version(
    str(definition.id), dataset_version_id="…", version_tag="my-range-1"
)
print(version.status)
```

The version is `MATERIALIZED` when the build succeeds. A group key that no installed builder handles fails here, when the features are built, not when the feature set is registered. A version that fails says `FAILED`, and its reason is in the Cadlag log, `./cadlag logs cadlag`.

Name your label builder in a training request's `label`, with the other fields of the Starter notebook's training cells:

```python
label = {"name": "my_range_2", "builder": "my_labels:ForwardRange", "params": {"bars_ahead": 2, "name": "range_2"}}
```

The run records the source text of your label builder's module with its SHA-256. Read it back by the label set's name:

```python
definition = next(item for item in client.label_sets.list() if item.name == "my_range_2")
source = client.label_sets.get_source(str(definition.id))
print(source.import_path, source.version, source.source_sha256)
```

A run that fails ends `FAILED`, and `client.pipeline.get_run(run_id).error` gives its reason.

## Edit it

- **Feature builders.** With the editable install, an edit applies at the next feature set build, backtest or training run, with no restart.
- **Label builders.** An edit applies at the next request too. Raise the builder's `version` with every edit: a run refuses changed source text under a `version` that the platform has already recorded. A label set whose builder version changes needs a new label set name.
- **Paper and live sessions.** A running session keeps the code it started with until `./cadlag restart`, and a new start is refused while the server holds an older copy of a module you edited. After the restart, running sessions run the edited files, except that when a strategy file whose SHA-256 a session's validated run recorded has changed, that session's deployment goes to `ERROR` with all its sessions, so do not edit a strategy file that a session trades.
- **The package itself.** A changed `pyproject.toml`, such as a new entry point or a new dependency, and a changed `work/requirements.txt` take effect at `./cadlag restart`.
- **Your client.** Restart the notebook's kernel to import the edited module.

## Worked examples in Starter

Starter publishes its own feature builders under `cadlag.features` in three styles:

| Style | Module | Group keys | Extra |
|---|---|---|---|
| Plain pandas and numpy | `cadlag_starter/features/builders.py` | `raw_` (percent change of a column), `ta_SMA`, `ta_RSI` | none |
| Wrapping TA-Lib | `cadlag_starter/features/talib_builders.py` | `ta_MACD`, `ta_ATR`, `ta_BBANDS` | `cadlag-starter[ta]` |
| A causal scikit-learn estimator | `cadlag_starter/features/sklearn_builders.py` | `sk_TREND` (slope and R² of a linear fit over the trailing `window` bars) | `cadlag-starter[sklearn]` |

- **Plain pandas.** `ReturnsFeatureBuilder` pairs each declared name with a `source` column. `TechnicalFeatureBuilder` computes SMA and RSI with a `timeperiod` parameter. The SMA/RSI recipe in `cadlag_starter.features` (`feature_config_payload()`) uses only these builders, so the base install computes it.
- **Wrapping a library.** `TalibFeatureBuilder` declares the longer prefixes `ta_MACD`, `ta_ATR` and `ta_BBANDS`, so it takes those groups while `ta_SMA` and `ta_RSI` stay with the pandas builder. It imports TA-Lib only inside `build()`. Without the `ta` extra, discovery still works, and computing one of its groups raises an error that names `cadlag-starter[ta]`.
- **A fitted estimator.** `SklearnFeatureBuilder` fits a `LinearRegression` for each row on that row's trailing window only, never on the whole series, which keeps the feature causal and passes the conformance check. It imports scikit-learn the same lazy way and names `cadlag-starter[sklearn]` when it is missing.

Starter's label builder, `cadlag_starter.labels:LargeMoveDirection`, is an `events` builder; the Training labels guide shows it.
