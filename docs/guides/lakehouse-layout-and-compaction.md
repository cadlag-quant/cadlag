# Lakehouse Layout and Compaction


The **lakehouse** is where an instance keeps its files: the market data you ingest, frozen dataset versions, features, labels, the training and validation rows of each training run, model files, predictions and backtest results. This guide shows what it holds, which of its files count as data, what to do when a directory is damaged, and how to compact the market data.

## 1. Where it is and what it holds

The lakehouse is the instance's lakehouse volume, `INSTANCE-lakehouse`, where `INSTANCE` is the instance name that `./cadlag status` shows. Inside the Cadlag container it is at `/var/lib/cadlag/lakehouse`, so you look at it through the container:

```bash
docker exec INSTANCE-cadlag-1 ls /var/lib/cadlag/lakehouse
```

It holds the instance's marker file and one folder for each kind of file:

```text
lakehouse/
├── cadlag-data-epoch.json  The instance's data-epoch marker
├── ohlcv/              Market data, one folder for each symbol and interval
│   └── symbol=PHANTOM_EURUSD/
│       └── interval=H1/
│           ├── _manifest.json
│           ├── 2025-07.parquet
│           └── 2025-07.1.parquet
├── ohlcv_replaced/     The bars that each replace overwrote, kept to undo it
├── snapshots/          Frozen dataset versions
├── features/           Computed features
├── labels/             Computed training labels
├── splits/             The training and validation rows of each training run
├── models/             Model files
├── predictions/        Stored model predictions
└── execution/          Backtest results
```

`cadlag-data-epoch.json` marks the instance's data. A start checks it against the database, so leave it in place: without it, a start of an instance that holds data is refused. A `cadlag-data-epoch.json.tmp` beside it is left by an interrupted write of the marker and is not data.

A backup of the instance holds the whole lakehouse, and a restore brings it back; the Install page describes both.

## 2. Only listed files are market data

Each `ohlcv/symbol=…/interval=…/` folder has a `_manifest.json` that lists its live files. Each month's bars are in a file named after the month, `2025-07.parquet`, and in later files of that month, `2025-07.1.parquet`, `2025-07.2.parquet` and so on, which ingests add. The numbers only grow, so a name such as `2025-07.52.parquet` is normal.

**Only the files that the manifest lists are data.** A read, an ingest and a compaction look only at those files. When two listed files hold a bar at the same time, the earlier file's bar is the one every read returns. An ingest never changes a file: it writes new files, then lists them in one step, so a read sees either the old files or the new ones.

Editing a folder by hand, adding, removing or renaming files without the manifest, is not supported. Add bars by ingesting them, and correct them by a replace ([Replacing OHLCV bars](ohlcv-replace.md)).

## 3. A damaged folder

A folder that holds Parquet files but no `_manifest.json`, or whose manifest cannot be read, is refused as corrupt. Nothing rebuilds it. Until it is mended, reads and ingests of that symbol and interval fail, the data catalog request answers with HTTP 500, and `compact-ohlcv` skips the folder. The refusal names the folder, in the Cadlag log (`./cadlag logs cadlag`) and in the skip line of `compact-ohlcv`:

```text
… holds OHLCV files but no _manifest.json; it is refused as corrupt
```

To recover:

- Restore the instance from a backup made before the damage, as the Install page describes.
- Or give up the bars of that symbol and interval: while no ingest of it runs, remove its folder, `ohlcv/symbol=…/interval=…/`, as a whole, then ingest its bars again. A folder with neither files nor a manifest reads as no bars. Frozen dataset versions are in `snapshots/` and keep their bars.

## 4. Compaction

In keep mode, an ingest adds a file to a month only if it brings in bars with new timestamps. Repeating the ingest with the same bars adds no files. **Compaction** merges each month's listed files into one. It changes no bar that a read returns, because it keeps the bar that a read already takes.

Compaction runs only when you run it. Run it inside the Cadlag container, first with `--dry-run`, which prints each month it would merge with its file count and changes nothing:

```bash
docker exec INSTANCE-cadlag-1 cadlag maintenance compact-ohlcv --dry-run
docker exec INSTANCE-cadlag-1 cadlag maintenance compact-ohlcv --symbol PHANTOM_EURUSD --interval H1 --month 2025-07
```

With no option it compacts every symbol and interval; `--symbol`, `--interval` and `--month YYYY-MM` narrow it. A month with one file is left as it is, so a second run changes nothing.

- **Waits.** Compaction of a symbol and interval waits for an ingest, a freeze or a QuestDB resync of it to finish, and they wait for it. A wait longer than `ohlcv.lock_wait_seconds` (300 seconds by default) skips that folder.
- **Exit status.** A folder skipped because it waited too long or is damaged (section 3) is printed with its reason, and the run goes on to the next folder. The exit status is 1 when it skipped a folder, otherwise 0. Run it again later for a folder that waited too long.
- **When to run it.** Run compaction when a month has many files. You can also run it before freezing a dataset or copying the lakehouse if you want one file per month.

## 5. Leftover files and replaced bars

- **Unlisted files.** A Parquet file or a `.tmp` file in an `ohlcv/symbol=…/interval=…/` folder that its manifest does not list is a leftover of a write that stopped. It is harmless: no read looks at it, and the next ingest of that symbol and interval removes it.
- **`ohlcv_replaced/`.** Each replace keeps the bars it overwrote here, in one file, so that you can undo it. These files are never read as market data, and nothing removes them by itself. `purge-replaced` removes those older than a number of days; once a file is removed, its replace can no longer be undone. [Replacing OHLCV bars](ohlcv-replace.md) describes undoing a replace and the purge.
