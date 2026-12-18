# CLI

Help text for every command the public packages install. On the Docker bundle you start, stop, back up and restore the instance with its `./cadlag` launcher, which the [Install page](../getting-started/install.md#commands) describes; `cadlag instance start` is the command the Cadlag container runs itself, not one you type.

## `cadlag`

```text
usage: cadlag [-h] <command> ...

Cadlag SDK command-line interface.

positional arguments:
  <command>
    test       Run the tests that installed Cadlag packages ship, with pytest.
    instance   Run the persistent runtime instance.
    maintenance
               Run manual data-retention and housekeeping tasks.

options:
  -h, --help   show this help message and exit
```

## `cadlag test`

```text
usage: cadlag test [-h] [-v] [-m MARKERS]

options:
  -h, --help            show this help message and exit
  -v, --verbose         Verbose pytest output.
  -m MARKERS, --markers MARKERS
                        pytest marker expression.
```

## `cadlag instance`

```text
usage: cadlag instance [-h] <command> ...

positional arguments:
  <command>
    start     Check the instance's database and lakehouse, then start the server.

options:
  -h, --help  show this help message and exit
```

## `cadlag instance start`

```text
usage: cadlag instance start [-h] [--upgrade] [--check-only] [--requirements FILE]
                             [--constraints FILE] [--overlay DIR]

options:
  -h, --help           show this help message and exit
  --upgrade            Migrate a database that is behind the platform's schema to the
                       current one before serving (default: on when
                       CADLAG_INSTANCE_UPGRADE is 1 or true).
  --check-only         Check the instance, with the migration that --upgrade permits,
                       print the outcome and exit without preparing the overlay or
                       starting the server.
  --requirements FILE  Install this requirements file into the overlay of user
                       packages before serving; needs --constraints and --overlay
                       (default: CADLAG_INSTANCE_REQUIREMENTS; none skips the
                       overlay).
  --constraints FILE   The constraints file the overlay installs under (default:
                       CADLAG_INSTANCE_CONSTRAINTS).
  --overlay DIR        The directory that holds the overlay (default:
                       CADLAG_INSTANCE_OVERLAY).
```

## `cadlag maintenance`

```text
usage: cadlag maintenance [-h] <command> ...

positional arguments:
  <command>
    purge-questdb    Delete expired rows from QuestDB WAL tables. Refuses an age below
                     retention.questdb_hot_days.
    purge-registry   Hard-delete expired terminal registry entities.
    purge-predictions
                     Delete expired PostgreSQL prediction-cache rows.
    compact-ohlcv    Merge each month's OHLCV Parquet files into one file.
    purge-replaced   Delete the prior-content files of OHLCV replaces older than DAYS.
    resync-questdb   Bring QuestDB into step with Parquet for pending ranges.

options:
  -h, --help         show this help message and exit
```

## `cadlag maintenance purge-questdb`

```text
usage: cadlag maintenance purge-questdb [-h] [--older-than DAYS] [--dry-run]

options:
  -h, --help         show this help message and exit
  --older-than DAYS  Retention threshold.
  --dry-run          Report rows without deleting them.
```

## `cadlag maintenance purge-registry`

```text
usage: cadlag maintenance purge-registry [-h] [--older-than DAYS]
                                         [--entity-type {all,models,strategies,datasets,features,labels,pipelines,sessions,predictions}]
                                         [--dry-run] [--yes]

options:
  -h, --help            show this help message and exit
  --older-than DAYS     Retention threshold.
  --entity-type {all,models,strategies,datasets,features,labels,pipelines,sessions,predictions}
                        Limit the purge to one entity family (default: all).
  --dry-run             Report candidates without deleting them.
  --yes                 Skip the irreversible-action confirmation.
```

## `cadlag maintenance purge-predictions`

```text
usage: cadlag maintenance purge-predictions [-h] [--older-than DAYS] [--dry-run]
                                            [--yes]

options:
  -h, --help         show this help message and exit
  --older-than DAYS  Retention threshold.
  --dry-run          Report rows without deleting them.
  --yes              Skip the irreversible-action confirmation.
```

## `cadlag maintenance compact-ohlcv`

```text
usage: cadlag maintenance compact-ohlcv [-h] [--symbol S] [--interval I]
                                        [--month YYYY-MM] [--dry-run]

options:
  -h, --help       show this help message and exit
  --symbol S       Compact only this symbol.
  --interval I     Compact only this interval.
  --month YYYY-MM  Compact only this month.
  --dry-run        Print the months that would be compacted without writing.
```

## `cadlag maintenance purge-replaced`

```text
usage: cadlag maintenance purge-replaced [-h] --older-than DAYS [--dry-run] [--yes]

options:
  -h, --help         show this help message and exit
  --older-than DAYS  Remove files whose ingestion is older than DAYS days.
  --dry-run          Report files without deleting them.
  --yes              Skip the irreversible-action confirmation.
```

## `cadlag maintenance resync-questdb`

```text
usage: cadlag maintenance resync-questdb [-h] [--symbol S] [--interval I] [--dry-run]

options:
  -h, --help    show this help message and exit
  --symbol S    Resync only this symbol.
  --interval I  Resync only this interval.
  --dry-run     List the pending ranges without writing.
```

## `cadlag-starter-ingest-mt5`

```text
usage: cadlag-starter-ingest-mt5 [-h] [--base-url BASE_URL]
                                 [--source {broker,csv,parquet,api}]
                                 [--source-id SOURCE_ID] --symbol SYMBOL --interval
                                 INTERVAL --start-date START_DATE --end-date END_DATE
                                 [--dataset-id DATASET_ID]
                                 [--dataset-name DATASET_NAME] [--file-path FILE_PATH]
                                 [--verify-readback]
                                 [--readback-source READBACK_SOURCE]

Ingest OHLCV data from an MT5 broker registration.

options:
  -h, --help            show this help message and exit
  --base-url BASE_URL   Cadlag API base URL.
  --source {broker,csv,parquet,api}
  --source-id SOURCE_ID
                        Broker registration key or source routing handle.
  --symbol SYMBOL       Trading symbol to ingest.
  --interval INTERVAL   Bar interval such as H1 or D1.
  --start-date START_DATE
                        Inclusive start date, ISO format.
  --end-date END_DATE   Inclusive end date, ISO format.
  --dataset-id DATASET_ID
                        Existing dataset family ID.
  --dataset-name DATASET_NAME
                        Dataset family name to resolve or create.
  --file-path FILE_PATH
                        CSV or Parquet path when using file-backed sources.
  --verify-readback     Query OHLCV rows after ingest.
  --readback-source READBACK_SOURCE
                        Readback source selector for the SDK data query.
```
