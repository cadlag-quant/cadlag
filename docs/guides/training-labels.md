# Training Labels



A training run learns to predict a **label**. This guide shows how you choose one, how you write your own, how you check it in a notebook before you train, and how you read it back afterwards. It continues the [ML trading guide](ml-trading-development-and-deployment.md): the examples use the `ingest`, `dataset_version` and `feature_definition` objects that its script returns, on the Starter sample, hourly, on `PHANTOM_EURUSD`.

The code blocks run as they are, in one notebook session from top to bottom: a later block uses the names that an earlier block defines. A block that shows its output needs no platform. A block that calls `client` needs a running platform, and it shows no output, because the data you get back is yours.

## 1. What a label is

A label is a column you want the model to predict: the next bar's return, whether the price is higher in five bars, the class of a move. You write the code that computes it, called a **label builder**. The platform does the rest: it checks what your builder returns, stores the labels as an artifact of their own, joins them to the features at training time, and scores the model against them.

Three facts shape everything below:

- **A label is computed from the feature frame.** Your builder receives the materialized features of one partition, with the feature warmup rows already removed, and returns the label columns for the same rows.
- **A label may read ahead.** The label at a row may use the rows up to `horizon` bars later, and no row after that. The `horizon` is the number of bars ahead your builder declares it reads, and the platform checks that you kept to it.
- **A label never exists at inference.** You train and validate against labels. A deployed model predicts without one.

## 2. Choosing a label

You pass the label on the training request as `label=`. It has three keys:

- `name` is the name of the label set, the record of one builder, version and params. You choose it: 1 to 128 letters, digits, `_`, `.` or `-`, starting with a letter or digit. Names are case-sensitive, so `ret_5` and `RET_5` are different label sets. Section 6 says what happens when you reuse a name.
- `builder` is the import path of the builder, `package.module:ClassName`.
- `params` are the builder's parameters. Each builder defines its own, and every one is required.

A request without `label=` is refused. The platform fills in no label.

Cadlag ships four builders in `cadlag_sdk.labels`. Each reads `bars_ahead` bars ahead of the `source` column and writes one column called `name`:

- `ForwardValue` is the value of `source`, `bars_ahead` bars ahead.
- `ForwardReturn` is the return over `bars_ahead` bars: `simple` is `x[t+h] / x[t] - 1`, and `log` is `ln(x[t+h] / x[t])`.
- `ForwardChange` is the difference `x[t+h] - x[t]`.
- `ForwardBinned` is a class: you give it a `measure` (`value`, `return`, `log_return` or `change`) and a strictly increasing list of `edges`, and the class is the number of edges strictly below the measure. A measure that equals an edge falls in the lower class, so with edges `[-0.015, 0.015]` a return of exactly `0.015` is class 1.

You can see exactly what each one gives before you train. `compose_labels()` runs a builder on any frame in your notebook, as the platform does at training. This block runs the four builders on six bars:

```python
import pandas as pd
from cadlag_sdk.labels import LabelSpec, compose_labels

index = pd.date_range("2026-01-05", periods=6, freq="h", tz="UTC", name="timestamp")
data = pd.DataFrame(
    {
        "high": [101.0, 103.0, 102.0, 100.0, 102.0, 101.0],
        "low": [99.0, 100.0, 98.0, 98.0, 99.0, 99.0],
        "close": [100.0, 102.0, 99.0, 99.0, 101.0, 100.0],
    },
    index=index,
)

examples = [
    ("ForwardValue", {"source": "close", "bars_ahead": 1, "name": "close_next"}),
    ("ForwardReturn", {"source": "close", "bars_ahead": 1, "method": "simple", "name": "ret_1"}),
    ("ForwardReturn", {"source": "close", "bars_ahead": 1, "method": "log", "name": "logret_1"}),
    ("ForwardChange", {"source": "close", "bars_ahead": 2, "name": "chg_2"}),
    (
        "ForwardBinned",
        {"source": "close", "bars_ahead": 1, "measure": "return", "edges": [-0.015, 0.015], "name": "dir3"},
    ),
]


def show(labels):
    column = labels.columns[0]
    print(column, [None if value is pd.NA else round(value, 4) for value in labels[column].tolist()])


for number, (builder, params) in enumerate(examples, start=1):
    spec = LabelSpec(name=f"example_{number}", builder=f"cadlag_sdk.labels:{builder}", params=params)
    show(compose_labels(data, spec))
```

```text
close_next [102.0, 99.0, 99.0, 101.0, 100.0, None]
ret_1 [0.02, -0.0294, 0.0, 0.0202, -0.0099, None]
logret_1 [0.0198, -0.0299, 0.0, 0.02, -0.01, None]
chg_2 [-1.0, -3.0, 2.0, 1.0, None, None]
dir3 [2, 0, 1, 2, 1, None]
```

Read the output row by row. The label at the first bar of `close_next` is 102, the close of the second bar. The last `bars_ahead` rows have no label, because no later bar exists to read, and `None` marks them. A row without a label is not a sample: it is never a training target and is never scored. `dir3` is the three-class label: class 0 is a return at or below -1.5%, class 2 a return above +1.5%, and class 1 the band between.

To train on one of these, pass it as `label=`. This call trains on the next bar's return:

```python
from cadlag_sdk import CadlagClient

client = CadlagClient(base_url="http://127.0.0.1:8000")

run = client.pipeline.start_training(
    model_name="starter_next_return",
    framework="tensorflow",
    feature_set_definition_id=feature_definition.id,
    dataset_id=ingest.dataset_id,
    dataset_version_id=dataset_version.id,
    symbol="PHANTOM_EURUSD",
    interval="H1",
    trainer_module_path="cadlag_starter.trainers.tensorflow_basic",
    label={
        "name": "ret_1",
        "builder": "cadlag_sdk.labels:ForwardReturn",
        "params": {"source": "close", "bars_ahead": 1, "method": "simple", "name": "ret_1"},
    },
    hyperparameters={"epochs": 3, "batch_size": 16, "window_size": 16},
)
print(run.pipeline_type, run.status)
```

The platform checks the request when you send it. A refusal raises an error and leaves nothing behind: no run, and no label set. Section 7 lists every check.

## 3. Writing a builder

When the four builders are not what you need, you write a class that subclasses `BaseLabelBuilder`. It has three parts:

- `version` is a string with no whitespace, such as `"1"`. You change it whenever you edit the module that defines the builder. The platform compares versions exactly, so `"2"` and `"02"` are different.
- `schema(params)` checks `params` and says what the builder produces: its columns, its `horizon` and its `sampling`. A missing or unknown key is an error that names the key.
- `build(data, params)` computes the columns. You return a frame on the same index as `data` that holds exactly the columns `schema()` named, in the same order. A NaN means there is no label for that row.

Your builder receives `data` as the feature frame: numeric columns on a unique, increasing UTC `DatetimeIndex` named `timestamp`. The timestamp is the index only, never a column. The text columns `provider` and `data_type` are removed before your code runs.

`sampling` says which rows may have no label:

- `every_bar` means every row has a label except the last `horizon` rows. A missing label anywhere else is an error.
- `events` means any row may have no label. A row without a label is not a sample, but it stays in the frame, because a model's input window may still read it.

### An `every_bar` builder

This builder labels each bar with the range of the next `bars_ahead` bars, as a fraction of the close. The server finds a builder by its import path, so a class defined inside a notebook cell cannot be used. Save the builder in a module of a package in your workspace, installed with `-e` on the server and in your client, as [Write your own builder](write-your-own-builder.md) shows. Your notebook then imports the same module for the previews below.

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

You use it by its import path, `my_labels:ForwardRange`. Run it on the six bars from section 2:

```python
spec = LabelSpec(name="range_2", builder="my_labels:ForwardRange", params={"bars_ahead": 2, "name": "range_2"})
show(compose_labels(data, spec))
```

```text
range_2 [0.05, 0.0392, 0.0404, 0.0303, None, None]
```

The last two rows have no label, as the `horizon` of 2 says. Every other row has one, as `every_bar` sampling requires.

### An `events` builder

An `events` builder labels only the rows you care about. The Starter package ships one, `cadlag_starter.labels:LargeMoveDirection`. A row is a sample only when the one-bar change into it is at least `threshold` in size, up or down. At such a row the label is class 1 when the `source` is higher `bars_ahead` bars later, and class 0 when it is equal or lower. The first row, and a large move in the last `bars_ahead` rows, have no later or earlier bar to compare with, so they have no label.

```python
close = [64.0, 80.0, 80.0, 60.0, 61.0, 70.0, 70.0, 35.0, 36.0, 35.0, 35.0, 70.0, 71.0, 80.0, 80.0, 40.0]
moves = pd.DataFrame(
    {"close": close},
    index=pd.date_range("2026-01-05", periods=len(close), freq="h", tz="UTC", name="timestamp"),
)
spec = LabelSpec(
    name="large_move",
    builder="cadlag_starter.labels:LargeMoveDirection",
    params={"source": "close", "threshold": 0.25, "bars_ahead": 2, "name": "large_move"},
)
labels = compose_labels(moves, spec)
show(labels)
print(int(labels["large_move"].notna().sum()), "of", len(labels), "rows are samples")
```

```text
large_move [None, 0, None, 1, None, None, None, 0, None, None, None, 1, None, None, None, None]
4 of 16 rows are samples
```

Twelve rows have no label. The row at 80 after 64 is a move of exactly 25%, which counts, and it is class 0 because the close two bars later is 60. The row at 35 after 70 is class 0 too: two bars later the close is 35 again, which is not higher.

The module also teaches the main rule of user builders. The platform keeps the text of the module that defines your builder, so you change `version` whenever you edit that module. Section 6 explains.

## 4. Previewing in a notebook

You can check a builder before you spend a training run on it. Three functions of `cadlag_sdk.labels` do what the platform does:

- `compose_labels(data, spec)` runs the builder and applies every label rule. It returns the labels with `float` columns as `Float64` and `class` columns as `Int64`.
- `check_label_builder_conformance(data, spec, check_rows)` checks the look-ahead bound. It returns the row positions it checked.
- `sample_window_ends(labels, columns, window_size)` returns the row positions where a window of `window_size` rows ends on a sample, which is what a trainer reads.

```python
from cadlag_sdk.labels import check_label_builder_conformance, sample_window_ends

spec = LabelSpec(name="range_2", builder="my_labels:ForwardRange", params={"bars_ahead": 2, "name": "range_2"})
labels = compose_labels(data, spec)
print("samples:", int(labels["range_2"].notna().sum()), "of", len(labels))
print("checked row positions:", check_label_builder_conformance(data, spec, check_rows=5))
print("window ends for a window of 2 rows:", sample_window_ends(labels, ["range_2"], 2).tolist())
```

```text
samples: 4 of 6
checked row positions: [0, 1, 2, 3]
window ends for a window of 2 rows: [1, 2, 3]
```

The check spreads `check_rows` row positions evenly from the first sample to the last row that has `horizon` rows after it. It recomputes the label at each position on the data cut off `horizon` rows after it, and compares the result with the label from the whole frame. When the range holds fewer positions than `check_rows`, it checks all of them, as above.

A builder that reads past its `horizon` fails the check. This one declares a `horizon` of 1 but takes the close two bars ahead where that bar exists:

```python
# file: leaky_labels.py
from collections.abc import Mapping
from typing import Any

import pandas as pd
from cadlag_sdk.labels import BaseLabelBuilder, LabelColumn, LabelSchema


class LeakyReturn(BaseLabelBuilder):
    version = "1"

    def schema(self, params: Mapping[str, Any]) -> LabelSchema:
        return LabelSchema(columns=[LabelColumn(name=params["name"], type="float")], horizon=1, sampling="every_bar")

    def build(self, data: pd.DataFrame, params: Mapping[str, Any]) -> pd.DataFrame:
        close = data[params["source"]]
        ahead = close.shift(-2).fillna(close.shift(-1))
        return pd.DataFrame({params["name"]: ahead / close - 1}, index=data.index)
```

`compose_labels()` accepts its output, because every label rule holds. The conformance check does not:

```python
from cadlag_sdk.labels import LabelConformanceError

spec = LabelSpec(
    name="leaky", builder="leaky_labels:LeakyReturn", params={"source": "close", "name": "leaky_ret"}
)
print("compose_labels gives", int(compose_labels(data, spec)["leaky_ret"].notna().sum()), "samples")
try:
    check_label_builder_conformance(data, spec, check_rows=5)
except LabelConformanceError as exc:
    print(exc)
```

```text
compose_labels gives 5 samples
label column 'leaky_ret' at 2026-01-05 00:00:00+00:00 depends on rows beyond its horizon of 1 or on the whole input: the full input gives -0.010000000000000009, the input truncated after 2026-01-05 01:00:00+00:00 gives 0.020000000000000018
```

The error names the column and the timestamp of the first label that changed, and it shows the two values: the label from the whole frame, and the label from the frame cut off `horizon` rows later. The platform runs the same check on the real partitions, so a leaking builder ends the run in LabelMaterialize, before it trains. A builder that fits something on all its rows, such as quantile bins over the partition, fails the same check, because cutting the input changes the fitted value. Pass fitted values in as `params` instead.

## 5. From label schema to model output

The label's schema decides what the model outputs. You do not state it again:

- One `float` column gives a regression model.
- One `class` column with `K` classes gives a classification model with `K` classes.
- Two or more `float` columns give a model with several outputs, one per column.
- Any other schema, such as several `class` columns or `class` and `float` columns together, is refused.

A class label needs `class_mapping`, because a label set gives no meaning to a class index: you do. The mapping holds exactly the keys `0` to `K - 1`, each with a name. A float label has no `class_mapping`, and a request that gives one is refused.

If you restate `output_type`, `n_classes` or `output_dims` in `hyperparameters`, the platform compares them with the schema and refuses a value that contradicts it. Leave them out and the platform derives them.

This call trains on the Starter's `events` builder. Its label is one class column with two classes, so the request carries a `class_mapping` with the keys 0 and 1:

```python
class_run = client.pipeline.start_training(
    model_name="starter_large_move",
    framework="tensorflow",
    feature_set_definition_id=feature_definition.id,
    dataset_id=ingest.dataset_id,
    dataset_version_id=dataset_version.id,
    symbol="PHANTOM_EURUSD",
    interval="H1",
    trainer_module_path="cadlag_starter.trainers.tensorflow_basic",
    label={
        "name": "large_move",
        "builder": "cadlag_starter.labels:LargeMoveDirection",
        "params": {"source": "close", "threshold": 0.002, "bars_ahead": 2, "name": "large_move"},
    },
    class_mapping={0: "not_higher", 1: "higher"},
    label_check_rows=5,
    hyperparameters={"epochs": 3, "batch_size": 16, "window_size": 16, "learning_rate": 0.001, "device": "cpu"},
)
print(class_run.pipeline_type)
```

The Starter trainers fit every label with a small head that uses a mean squared error loss, so for a real classifier you write your own trainer with a softmax output and a cross-entropy loss.

## 6. Changing a builder

The platform ties a label set to the exact builder that made it, so a label can be trusted later. It does this in two places:

- **The label set name.** A name is bound to one builder, one `version`, one set of `params` and one schema. If you send the same name with anything different, the platform refuses the request with a `ConflictError` (409) that names the fields that differ. Choose a new name for the new label set.
- **The builder's source text.** The first time a label set uses a builder you wrote, the platform stores the full text of the module that defines it, and its SHA-256. From then on, that import path and `version` mean that text. If you send the same import path and `version` with other text, the platform refuses the request with a `ConflictError` (409) that names the import path and the version. Any edit counts, a comment included, so `version` is how you tell the platform that you changed the module.

What you do depends on what you change:

- **You change only the `params`.** You choose a new label set name.
- **You edit the builder module.** You bump `version`, as below, and you choose a new label set name too, because the old name is bound to the old `version`.

```diff
 class ForwardRange(BaseLabelBuilder):
-    version = "1"
+    version = "2"
```

The old label set, its labels and its stored source text stay as they were. The platform never runs the stored text. It stores it so that you can read it back (section 8), and so that an import path and `version` cannot silently change meaning.

### When an edit applies

With your package installed with `-e`, an edit to a builder applies at the next request, with no restart. A package installed without `-e` is a copy, and an edit to its source never applies. A running paper or live session keeps the code it started with until `./cadlag restart`, and the restart moves running sessions onto the files as they are then, except that when a strategy file whose SHA-256 a session's validated run recorded has changed, that session's deployment goes to `ERROR` with all its sessions, so do not edit a strategy file that a session trades. [Write your own builder](write-your-own-builder.md) lists what each kind of edit needs.

Two refusals tell you that an edit needs more. The first answers a request after you edit the module and keep its `version`; the second ends a run whose builder module you edit while the run uses it:

```text
Builder '…' version '…' is already bound to different source text (stored SHA-256 …, request SHA-256 …); a changed builder module needs a new builder version.
label builder module '…' changed while this run was using it; a changed builder module needs a new builder version and a new label set name
```

After either, raise `version`, choose a new label set name, and send the request again. A run that ends with the second has already bound the builder's text from before your edit to its `version`, so the same request sent again is refused.

To train again on an old label set:

- **A built-in builder** never changes within a major release. Its `version` stays `1` and its output for the same `params` stays the same, so you can always train again on a label set that a built-in made. New behaviour arrives as a new `params` value or a new builder. A built-in that you import into your own module is still the built-in: Cadlag records it as `cadlag_sdk.labels:ForwardReturn`, with no source text.
- **Your own builder.** After you bump `version`, a run that names the old label set is refused with a `ConflictError` (409), because the name is bound to the old `version`. Keep the builder module as it was, with its old `version`, for as long as you want to train on that label set. Put new behaviour in a new class and a new label set name.

## 7. Every check and its error

Each check runs in one of three places:

- **Your notebook.** `schema()`, `compose_labels()` and `check_label_builder_conformance()` raise `LabelBuildError` (`LabelConformanceError` for the look-ahead check). Nothing reaches the platform.
- **Admission.** The platform checks the request when you call `start_training()`, before the run exists. A refused request raises `ValidationError` (422) or `ConflictError` (409) and leaves no run and no label set. The error's `response` holds the refusal, which names the field, the column or the module.
- **LabelMaterialize.** This stage of the run builds the labels from the real feature files. A failure here ends the run `FAILED`, and the run's `error` names the column, and the timestamp where there is one.

| Check | Where it runs | Error | What the error names |
|---|---|---|---|
| `label=` is missing, lacks `name`, `builder` or `params`, or holds a key the label does not define | Admission | `ValidationError` (422) | The field |
| `label_check_rows` is below 2 | Admission | `ValidationError` (422) | The field |
| The request holds `target_column`, or any other field it does not define | Admission | `ValidationError` (422) | The field |
| The builder does not import, is not a `BaseLabelBuilder`, or has no `version` | Your notebook, then admission | `LabelBuildError`, then `ValidationError` (422) | The import path |
| A builder param is missing, unknown or has a value the builder refuses | Your notebook, then admission | `LabelBuildError`, then `ValidationError` (422) | The param |
| The source text of your builder module cannot be read | Admission | `ValidationError` (422) | The module |
| The import path and `version` were used before with other source text | Admission | `ConflictError` (409) | The import path and version |
| The label set name exists with another builder, `version`, `params` or schema | Admission | `ConflictError` (409) | The fields that differ |
| The label schema cannot be trained | Admission | `ValidationError` (422) | The schema |
| `output_type`, `n_classes` or `output_dims` contradicts the schema | Admission | `ValidationError` (422) | The setting |
| `class_mapping` is missing or lacks exactly the keys 0 to K - 1 for a class label, or is given for a float label | Admission | `ValidationError` (422) | `class_mapping` |
| A label column has the name of a feature column | Admission when you give a `feature_set_version_id` whose schema is known, otherwise LabelMaterialize | `ValidationError` (422), or the run ends `FAILED` | The column |
| The labels break a label rule: wrong index or columns, a value that is not finite, a class outside its range, a missing label before the last `horizon` rows of an `every_bar` label, or no samples | Your notebook, then LabelMaterialize | `LabelBuildError`, then the run ends `FAILED` | The column, and the timestamp where there is one |
| A label reads past its `horizon`, or depends on all rows | Your notebook, then LabelMaterialize | `LabelConformanceError`, then the run ends `FAILED` | The column and the timestamp |
| Two runs started together use the same new label set name with different specs, or the same new import path and version with different source | LabelMaterialize, for the later run | The run ends `FAILED` | The label set name, or the import path and version |

### Rows lost before training

Three things take rows out of the training data, and you can count them. The feature builders drop the warmup rows they cannot compute. Your label's `horizon` leaves the last rows without a label, under `every_bar`. And a trainer reads windows of `window_size` rows, so a sample needs `window_size - 1` rows before it. Features come first:

```python
import numpy as np

bars = 40
prices = pd.DataFrame(
    {"close": np.linspace(100.0, 110.0, bars)},
    index=pd.date_range("2026-01-05", periods=bars, freq="h", tz="UTC", name="timestamp"),
)
features = prices.assign(sma_5=prices["close"].rolling(5).mean()).dropna()
spec = LabelSpec(
    name="close_ahead",
    builder="cadlag_sdk.labels:ForwardValue",
    params={"source": "close", "bars_ahead": 3, "name": "close_ahead"},
)
labels = compose_labels(features, spec)
windows = sample_window_ends(labels, ["close_ahead"], 8)
print("bars:", bars)
print("lost to feature warmup:", bars - len(features))
print("lost to the horizon:", int(labels["close_ahead"].isna().sum()))
print("samples:", int(labels["close_ahead"].notna().sum()))
print("windows of 8 rows that end on a sample:", len(windows))
```

```text
bars: 40
lost to feature warmup: 4
lost to the horizon: 3
samples: 33
windows of 8 rows that end on a sample: 26
```

Here 40 bars give 33 samples, and 26 windows of 8 rows. Count your own rows the same way before you train on a short history.

### Training defaults

A training setting that your request leaves out is filled in by the platform: `window_size`, `epochs`, `batch_size`, `learning_rate` and `device` for the trainer, and `label_check_rows` for the look-ahead check, all from the platform's settings, and `feature_list` with a default list of features. The platform reports every one it fills, as one message per setting, and it stores the full list with the model.

The messages appear as the stages that fill them finish, so you read the run again to see them. The SDK raises a Python `UserWarning` for each message when it reads a run. To collect them instead of printing them to your console, record the warnings:

```python
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    run = client.pipeline.get_run(run.id)

for warning in caught:
    print(warning.message)
```

A message names the setting and the value the platform used. For the first training call of section 2, which set `epochs`, `batch_size` and `window_size` and left out the rest, they read like this. The `feature_list` message is not shown, because it carries the whole list:

```text
Training default applied: label_check_rows=5
Training default applied: learning_rate=0.001
Training default applied: device=cpu
```

The `device` message carries the device that the platform's setting `auto` resolved to, `cpu` or `cuda`. The platform reports only the settings it fills itself. A trainer you write may fill others inside its own code, and the platform cannot see those.

## 8. Reading a label set back

After a training run, the platform holds a label set and one label version for each partition. These calls read them:

- `client.label_sets.list()` and `get(definition_id)` return the label set definitions: the name, the builder's version, its params and its schema.
- `get_source(definition_id)` returns the builder's import path and `version` with the stored source text and its SHA-256. For one of the four built-in builders of `cadlag_sdk.labels`, both are `None`.
- `list_versions(definition_id=...)` and `get_version(version_id)` return the label versions. Archived versions are listed only when you ask for `status="ARCHIVED"`.
- `verify(version_id)` recomputes a stored version with the builder installed now, and compares the result with the stored labels. It reports a match or a mismatch for each column, with the number of rows that differ. It changes no status. If the builder installed now has a different `version` from the one that made the labels, it refuses with a `ConflictError` (409) that names both versions and recomputes nothing. It can take long on a large partition, so you can pass `read_timeout`.

```python
definition = client.label_sets.list()[0]
print(definition.name, definition.builder_version)

source = client.label_sets.get_source(definition.id)
print(source.import_path, source.version, source.source_sha256)

version = client.label_sets.list_versions(definition_id=definition.id)[0]
check = client.label_sets.verify(version.id)
print(check.match, {column: result.differing_rows for column, result in check.columns.items()})
```

You also move a label version through its life. `update_status()` marks a materialized version `STALE` when you no longer trust it, and no model holds that back. It archives a version that is materialized, stale or failed, when you are done with it. Archiving is refused while a model that is not retired lists the version. The refusal is a `ConflictError` (409) that names the models:

```python
from cadlag_sdk.client import ConflictError

stale = client.label_sets.update_status(version.id, "STALE", reason="the threshold changed")
print(stale.status)

try:
    client.label_sets.update_status(version.id, "ARCHIVED")
except ConflictError as exc:
    print(exc)
```

Retire the models first, or keep the version `STALE`.

## 9. What Cadlag does not do

- It does not interpret your label. A label is numbers and classes; the meaning is yours, and `class_mapping` is where you write it down.
- It keeps the labels and the text of your builder's module, and it does not re-run old builder code. `verify()` runs the builder you have installed now, and tells you when that no longer reproduces the stored labels.
- It does not fit anything on your labels. Each partition is computed on its own, so nothing a builder learns from the validation rows can reach the training rows.
- It does not choose a label for you. Every training request names one.
