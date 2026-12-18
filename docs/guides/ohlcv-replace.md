# Replacing OHLCV Bars



An ingest brings bars into the platform. By default it only adds the bars you do not have yet. This guide shows the second mode, **replace**, which makes a range of stored bars equal the data you send: use it to correct bars, to drop bars that should not be there, or to add bars that are missing. It also shows how a replace is recorded, how to undo it, and what to do when something goes wrong.

The code blocks run as they are, in one notebook session from top to bottom: a later block uses the names that an earlier block defines. A block that shows its output prints exactly that text. The examples ingest daily bars from CSV files that the first block writes. Run them from the instance's workspace, `work/`: the block writes each file there, and the server reads it from the same path. In your own work the file is yours, and `file_path` is a path under `work/`.

## 1. Two modes

One ingest covers one symbol and one interval. `on_existing` chooses what it does with bars the platform already holds:

| | `keep` (the default) | `replace` |
|---|---|---|
| What it does | Stores only the timestamps that are not stored yet. A stored bar is never changed. | Makes the stored range equal your data: bars at stored timestamps take your values, stored bars your data lacks are removed, and new timestamps are added. |
| Its range | `start_date` and `end_date`, both required | `replace_start` and `replace_end`, both required |
| Reports | `value_conflicts`: bars you offered at a stored timestamp whose values differ | `replaced`, `unchanged`, `removed` and `inserted` |

Each mode refuses the other's range. A `keep` ingest takes dates and no bounds, and a `replace` takes bounds and no dates; the platform refuses a request that mixes them before it starts.

This block connects, and defines the helper that writes the CSV files of the examples, one daily bar per date:

```python
import warnings
from datetime import date, timedelta
from pathlib import Path

from cadlag_sdk import CadlagClient

client = CadlagClient(base_url="http://127.0.0.1:8000")


def write_bars(name, first, last, skip=(), changed=()):
    """Write one daily bar per date from first to last; a bar in `changed` closes at 9.0 instead of 1.5."""
    lines = ["datetime,open,high,low,close,volume"]
    day = first
    while day <= last:
        if day not in skip:
            close = 9.0 if day in changed else 1.5
            lines.append(f"{day.isoformat()} 00:00:00,1.0,2.0,0.5,{close},10.0")
        day += timedelta(days=1)
    Path(name).write_text("\n".join(lines) + "\n")
    return str(Path(name).resolve())


COMMON = dict(source="csv", source_id="local", symbol="EURUSD", interval="D1", dataset_name="EURUSD-D1")
```

## 2. Keep mode and value conflicts

This ingest stores 60 daily bars, from March 1 to April 30, 2025, except March 6:

```python
first = client.data.ingest(
    **COMMON,
    start_date="2025-03-01",
    end_date="2025-04-30",
    file_path=write_bars("bars.csv", date(2025, 3, 1), date(2025, 4, 30), skip={date(2025, 3, 6)}),
)
print(first.on_existing, first.rows_ingested, first.parquet_rows, first.value_conflicts)
```

```text
keep 60 60 0
```

Ingesting the same file again would store nothing new. Suppose the file now has one corrected bar, March 4. A `keep` ingest leaves the stored bar as it is, and tells you that the bars differ: by the count and the first timestamps in `value_conflicts` and `value_conflict_examples`, and by a Python `UserWarning`. A notebook shows the warning on its own. Here the block records it with `warnings.catch_warnings(record=True)` so that it can print it:

```python
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    again = client.data.ingest(
        **COMMON,
        start_date="2025-03-01",
        end_date="2025-04-30",
        file_path=write_bars(
            "bars-corrected.csv", date(2025, 3, 1), date(2025, 4, 30), skip={date(2025, 3, 6)}, changed={date(2025, 3, 4)}
        ),
    )
print(again.rows_ingested, again.parquet_rows, again.value_conflicts)
print([moment.date().isoformat() for moment in again.value_conflict_examples])
print(len(caught))
print(caught[0].message)
```

```text
60 0 1
['2025-03-04']
1
1 offered bar(s) matched a stored timestamp with different values and were not stored (for example at 2025-03-04T00:00:00+00:00). To overwrite a range with the new values, ingest it with on_existing="replace".
```

Two bars are equal when their `open`, `high`, `low`, `close` and `volume` are exactly equal; the `provider` is not compared, because a series holds one provider and an ingest of another provider is refused. The examples list at most ten timestamps, the earliest. To overwrite the bar, use a replace.

## 3. Replacing a range

A replace names its range with UTC timestamps, `replace_start` and `replace_end`, both **inclusive** on the bar's open time: a bar is in the range when `replace_start <= open time <= replace_end`. A value with no UTC offset is read as UTC, and one with another offset is converted to UTC. In the SDK a bound is a `datetime` or an ISO 8601 string.

The new data must cover the range, because the replace makes the range equal it. This one covers March 3 to March 9. Against the stored bars it changes March 4, leaves out March 5, and adds March 6, which was missing:

```python
replaced = client.data.ingest(
    **COMMON,
    file_path=write_bars(
        "march.csv", date(2025, 3, 3), date(2025, 3, 9), skip={date(2025, 3, 5)}, changed={date(2025, 3, 4)}
    ),
    on_existing="replace",
    replace_start="2025-03-03T00:00:00Z",
    replace_end="2025-03-09T00:00:00Z",
)
```

The platform refuses a replace it cannot make exactly, before it changes anything. The refusals are:

- a CSV or Parquet row outside the range;
- a range that ends in an interval that has not closed yet;
- new data with no row in the range, because a replace never empties a range;
- a range that holds no stored bar, because there would be nothing to undo; use a `keep` ingest to add those bars;
- a timestamp that appears twice in the new data;
- a `provider` that disagrees with the one in a Parquet file, or a `provider` on a broker ingest, whose provider comes from the broker;
- data from another provider than the series holds, and a Parquet file that holds more than one provider: to correct a broker's bars from a file, pass the series' provider as the request `provider`;
- a `symbol` that is not safe as a path segment: empty, `.` or `..`, or holding `/`, `\` or a control character.

Each one raises `ValidationError` in the SDK, and the platform's explanation, which names the field, row or timestamp, is `error.response["detail"]`. This file has a row on March 10, outside the range:

```python
from cadlag_sdk.client.exceptions import ValidationError

try:
    client.data.ingest(
        **COMMON,
        file_path=write_bars("too-wide.csv", date(2025, 3, 3), date(2025, 3, 10)),
        on_existing="replace",
        replace_start="2025-03-03T00:00:00Z",
        replace_end="2025-03-09T00:00:00Z",
    )
except ValidationError as error:
    print("refused:", error.response["detail"])
```

```text
refused: Row at 2025-03-10T00:00:00+00:00 is outside the replace range 2025-03-03T00:00:00+00:00 to 2025-03-09T00:00:00+00:00
```

A refusal changes no bar.

## 4. What a replace returns

The result counts what the replace did to the range. The four counts are disjoint: `replaced` are your rows at a stored timestamp whose values differ, `unchanged` are your rows at a stored timestamp with equal values, `removed` are the stored bars of the range your data lacks, and `inserted` are your rows at a timestamp that was not stored. So `replaced + unchanged + inserted` is the number of rows you sent, and `replaced + unchanged + removed` is the number of bars the range held.

```python
print(replaced.on_existing, replaced.rows_ingested, replaced.parquet_rows)
print(replaced.replaced, replaced.unchanged, replaced.removed, replaced.inserted)
print(replaced.questdb_pending)
print(Path(replaced.prior_content_uri).parent.parent.parent.name)
```

```text
replace 6 6
1 4 1 1
False
ohlcv_replaced
```

`prior_content_uri` is the file where the platform saved the bars the range held before the replace, `ohlcv_replaced/symbol=<symbol>/interval=<interval>/<ingestion_ref>.parquet` under the lakehouse. It is never read as market data. Section 6 uses it to undo the replace. `questdb_pending` is explained in section 7.

## 5. Frozen versions and a replace

A frozen dataset version is a snapshot, and a replace never changes one. If the replaced range overlaps frozen versions of the dataset, the result lists them in `affected_dataset_versions` and the SDK raises a `UserWarning`. A version overlaps when its dates meet the range's dates in UTC, so it may be listed although it ends on the first day of the range.

This block freezes March, then replaces three bars inside it, correcting March 11:

```python
version = client.datasets.freeze(
    first.dataset_id, start_date="2025-03-01", end_date="2025-03-31", version_tag="snap-before-correction"
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    corrected = client.data.ingest(
        **COMMON,
        file_path=write_bars("second.csv", date(2025, 3, 10), date(2025, 3, 12), changed={date(2025, 3, 11)}),
        on_existing="replace",
        replace_start="2025-03-10T00:00:00Z",
        replace_end="2025-03-12T00:00:00Z",
    )
print(corrected.replaced, corrected.unchanged, corrected.removed, corrected.inserted)
print([affected.version_tag for affected in corrected.affected_dataset_versions])
print(len(caught))
print(caught[0].message)
```

```text
1 2 0 0
['snap-before-correction']
1
The replaced range overlaps 1 frozen dataset version(s): snap-before-correction. Those versions were not changed; a re-freeze uses the new bars.
```

The version `snap-before-correction` still holds the old bars. To use the corrected bars, freeze the dataset again under a new tag. Freezing and replacing the same symbol and interval wait for each other: a freeze that started before a replace finishes first, so the replace sees its version.

## 6. Undoing a replace

A replace is undone by a replace. Replace the same symbol, interval and range with the prior-content file: `source="parquet"`, `file_path` set to `prior_content_uri`, and no `provider`, so that the file's own `provider` column is used. The undo is itself a replace and has its own prior-content file, so it can be undone in turn.

```python
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    undone = client.data.ingest(
        source="parquet",
        source_id="undo",
        symbol="EURUSD",
        interval="D1",
        dataset_name="EURUSD-D1",
        file_path=corrected.prior_content_uri,
        on_existing="replace",
        replace_start="2025-03-10T00:00:00Z",
        replace_end="2025-03-12T00:00:00Z",
    )
print(undone.replaced, undone.unchanged, undone.removed, undone.inserted)
bars = client.data.query_ohlcv("EURUSD", "D1", "2025-03-10", "2025-03-12", source="parquet")
print([bar.close for bar in bars])
```

```text
1 2 0 0
[1.5, 1.5, 1.5]
```

The three bars are back as they were before the correction. The prior-content file stays until `cadlag maintenance purge-replaced` removes it (section 10); once it is removed, the replace can no longer be undone.

## 7. When QuestDB lags

The platform keeps bars in two places: Parquet, which is the source of truth, and QuestDB, a copy that serves recent reads. A replace changes Parquet first, then brings QuestDB into step and checks it, for up to `ohlcv.questdb_sync_seconds` (10 seconds by default). If QuestDB fails or is too slow, the replace has still succeeded: the result has `questdb_pending` true, and the SDK raises a `UserWarning`. The range is marked pending, and the platform reads it from Parquet until QuestDB catches up, so a read with the default `source="auto"` is correct.

```python
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    lagging = client.data.ingest(
        **COMMON,
        file_path=write_bars("april.csv", date(2025, 4, 14), date(2025, 4, 16), changed={date(2025, 4, 15)}),
        on_existing="replace",
        replace_start="2025-04-14T00:00:00Z",
        replace_end="2025-04-16T00:00:00Z",
    )
print(lagging.questdb_pending, lagging.questdb_rows, lagging.parquet_rows)
print(len(caught))
print(caught[0].message)
```

```text
True 0 3
1
The replace succeeded and reads are correct, but QuestDB has not caught up yet. It is resynced at the next ingest of that symbol and interval, at restart, or by `cadlag maintenance resync-questdb`. Until then a read forced to source="questdb" may return the range as it was before the replace, in whole or in part.
```

QuestDB is brought into step again in three ways, whichever comes first: at the next ingest of that symbol and interval, which first resyncs its own pending ranges; when the platform restarts; and by `cadlag maintenance resync-questdb` (section 10). Until then, a read that you force to `source="questdb"` ignores the pending range, and may return it as it was before the replace, in whole or in part.

## 8. Waiting for locks

An ingest holds a lock on its symbol and interval for the whole write. A freeze, a QuestDB resync and a compaction of that symbol and interval take the same lock, so an ingest waits for each of them and each of them waits for an ingest. `purge-questdb` takes the lock of a whole interval, not of one symbol: an ingest of any symbol at that interval waits for it, and it waits for every ingest running at that interval. A request that finds the lock busy waits for up to `ohlcv.lock_wait_seconds` (300 seconds by default) and then fails with HTTP 409, which the SDK raises as `ConflictError`. **A 409 means no stored bar changed**, and you can retry later.

The wait is longer than the SDK's default read timeout of 30 seconds, so a busy ingest would end in a `TimeoutError` before it ends in a 409. To get the 409, pass `read_timeout`, in seconds, above the lock wait plus the time the ingest itself takes. It applies to that call only:

```python
from cadlag_sdk.client.exceptions import ConflictError

try:
    more = client.data.ingest(
        **COMMON,
        start_date="2025-05-01",
        end_date="2025-05-10",
        file_path=write_bars("may.csv", date(2025, 5, 1), date(2025, 5, 10)),
        read_timeout=900.0,
    )
except ConflictError as error:
    print("A lock stayed busy, so no stored bar changed:", error)
else:
    print("The ingest finished:", more.rows_ingested, "rows offered")
```

```text
The ingest finished: 10 rows offered
```

A `TimeoutError` from `ingest()` leaves the outcome unknown. The request is a POST, so the SDK does not retry it, and the platform may still be running the ingest. Repeating a `keep` ingest is safe, because it stores only the timestamps that are not stored yet. Before repeating a `replace`, wait until the server's bound has passed, the lock wait plus the time the ingest itself takes. Then query the audit log through the SDK's audit client for `begin_ingestion` events of `entity_type` `dataset_ingestion` since the call, whose `new_value` has the same `symbol`, `interval`, `on_existing` of `replace` and range. For each, look at the events of the same `entity_id`. An `ohlcv_replaced` event means that replace completed, and its `new_value` names the `prior_content_uri` that undoes it. A `status_change:PENDING->FAILED` event means it failed and changed nothing. With neither, the replace is still running, was left PENDING (section 9), or your operator resolved it in the database, which writes no event: do not repeat it, and ask your operator whether its data was written. With no matching `begin_ingestion` event, the request never began.

## 9. A replace left PENDING

Every ingest is recorded in the dataset's ingestion records. A record is created PENDING before anything is written, and becomes COMPLETED or FAILED. If the platform stops during an ingest, or fails to record its result after a successful write, the record stays PENDING. In the second case the replace has happened, and the platform answers with HTTP 500 whose `detail` names the `ingestion_ref`. The data already written is correct, and a pending QuestDB range keeps reads correct.

Nothing resolves a PENDING record by itself, and no route or command changes it. Your operator resolves it, after its request has ended and before the next ingest of that symbol and interval:

- **A `keep` ingest:** set the record's `status` to `FAILED`, with an `error_detail`. Running the same ingest again stores only the bars still missing.
- **A `replace`:** read the range with `source="parquet"` and compare it with the prior-content file, which is named by the `ingestion_ref` under `ohlcv_replaced/`, on the stored OHLCV columns. When the file is missing or unreadable, or holds exactly the stored bars, Parquet is unchanged: set `FAILED`, with an `error_detail`. Otherwise Parquet holds the new range: set `COMPLETED`, with `completed_at`, and leave the counts empty. The file undoes the replace.

A change made in the database writes no audit event, so a caller whose request timed out cannot see it there: tell that caller whether the data was written (section 8). The record is then aged like any other by `purge-replaced`.

## 10. Maintenance commands

Four commands look after replaced data. They run inside the instance's Cadlag container, whose name is the instance name followed by `-cadlag-1`; `./cadlag status` shows the instance name. Each command below is the form you type, with `INSTANCE` standing for that name. Each has a `--dry-run` flag that reports what it would do and changes nothing.

`purge-replaced` removes the prior-content files of replaces older than a number of days. Its age is the time the ingestion completed, or was created, if it failed. It skips and reports a file whose ingestion is still PENDING, a file that no ingestion record names, and any path outside `ohlcv_replaced/`. Every file it removes writes an audit event, and a replace whose file is removed can no longer be undone, so run it with `--dry-run` first:

```bash
docker exec INSTANCE-cadlag-1 cadlag maintenance purge-replaced --older-than 30 --dry-run
docker exec INSTANCE-cadlag-1 cadlag maintenance purge-replaced --older-than 30 --yes
```

A purge asks you to confirm, which needs a terminal: `--yes` confirms it in the command, or run it with `docker exec -it` and answer the question.

`resync-questdb` brings QuestDB into step for every pending range. Select one symbol and interval, or leave them out to resync all:

```bash
docker exec INSTANCE-cadlag-1 cadlag maintenance resync-questdb --dry-run
docker exec INSTANCE-cadlag-1 cadlag maintenance resync-questdb --symbol EURUSD --interval D1
```

`compact-ohlcv` merges the Parquet files of each month. A replace writes new files, so compaction keeps the directory small; the [lakehouse guide](lakehouse-layout-and-compaction.md) describes it:

```bash
docker exec INSTANCE-cadlag-1 cadlag maintenance compact-ohlcv --symbol EURUSD --interval D1 --dry-run
```

`purge-questdb` drops expired QuestDB partitions, with the rows a replace flagged as removed. It refuses an age below `retention.questdb_hot_days` (90 days by default), because QuestDB must keep the bars that reads take from it. While it drops the partitions of one interval it holds that interval's lock, so an ingest of any symbol at that interval waits for it, and can end in the 409 of section 8:

```bash
docker exec INSTANCE-cadlag-1 cadlag maintenance purge-questdb --older-than 90 --dry-run
```
